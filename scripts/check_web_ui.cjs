// Requires Playwright on NODE_PATH; the fixture never calls a model API.
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { existsSync, mkdirSync, readFileSync } = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

async function checkApprovals(context, url, errors) {
  const page = await context.newPage();
  const peer = await context.newPage();
  const decisions = [];
  for (const tab of [page, peer]) {
    tab.on('pageerror', error => errors.push(error.message));
    tab.on('request', req => {
      if (!req.url().endsWith('/api/rpc')) return;
      const { method, params } = req.postDataJSON();
      if (method === 'approval.resolve') decisions.push(params);
    });
    await tab.goto(url);
    await tab.waitForFunction(() => state.selectedSession && !elements.promptInput.disabled);
  }
  const workspace = await page.evaluate(() => bootstrap.workspace);
  const file = name => path.join(workspace, name + '.txt');
  const request = async (tab, name) => {
    if (tab === page || tab === peer) {
      await tab.click('#new-session');
    } else {
      await tab.waitForSelector('.mode-button[data-mode-id="ask"][aria-pressed="true"]');
    }
    await tab.click('.mode-button[data-mode-id="build"]');
    await tab.fill('#prompt-input', name);
    await tab.click('#send-prompt');
    await tab.waitForSelector('#approval-panel');
    assert.match(await tab.innerText('#approval-details'), new RegExp(name));
    assert(!existsSync(file(name)));
    return tab.evaluate(async () => {
      const sessionID = selectedSessionID();
      const { projection } = await rpc('session.read', { session_id: sessionID });
      return { sessionID, requestID: projection.pending_approval.request_id };
    });
  };
  const select = async (tab, approval) => {
    await tab.click('.session-item[data-session-id="' + approval.sessionID + '"]');
    await tab.waitForFunction(id => selectedSessionID() === id, approval.sessionID);
  };
  const panel = tab => tab.evaluate(() => {
    const sessionID = selectedSessionID();
    if (elements.approvalPanel.hidden) return null;
    return { sessionID, requestID: state.pendingApprovals.get(sessionID).payload.request_id };
  });
  const a = await request(page, 'approval-a');
  const b = await request(peer, 'approval-b');
  const sequence = await peer.evaluate(async id =>
    (await rpc('session.read', { session_id: id })).projection.latest_sequence, b.sessionID);
  await page.waitForFunction(([id, seq]) => state.lastSequence.get(id) >= seq, [b.sessionID, sequence]);
  const foreground = await panel(page);
  await select(page, b);
  const switched = await panel(page);
  await select(page, a);
  const returned = await panel(page);
  await peer.reload();
  await peer.waitForFunction(() => state.selectedSession);
  if (await peer.evaluate(() => selectedSessionID()) !== b.sessionID) await select(peer, b);
  assert.deepEqual({ foreground, switched, returned, reloaded: await panel(peer) },
    { foreground: a, switched: b, returned: a, reloaded: b });
  assert.deepEqual(decisions, []);
  assert.match(await page.innerText('#approval-details'), /approval-a/);
  assert.match(await peer.innerText('#approval-details'), /approval-b/);
  await page.click('[data-approval="allow_once"]');
  await page.waitForSelector('#prompt-input:enabled');
  assert.equal(readFileSync(file('approval-a'), 'utf8').trim(), 'approval-a');
  await select(page, b);
  assert.deepEqual(await panel(page), b);
  const waiting = await page.evaluate(async id =>
    (await rpc('session.read', { session_id: id })).projection, b.sessionID);
  await peer.click('[data-approval="deny"]');
  await page.waitForSelector('#prompt-input:enabled');
  assert.equal(await panel(page), null);
  // Deliver the old snapshot after the other tab's decision and the terminal event.
  await page.evaluate(snapshot => loadProjection(snapshot), waiting);
  assert.equal(await panel(page), null);
  assert(await page.isEnabled('#prompt-input'));
  assert(!existsSync(file('approval-b')));
  await select(page, a);
  await page.evaluate(() => openSide({ message_index: 0, start: 0, length: 8 }));
  const frame = async () => (await page.waitForSelector('#side-frame iframe')).contentFrame();
  const side = await request(await frame(), 'approval-side');
  await page.locator('.thread-link').filter({ hasText: 'approval-side' }).getByText('待审批').waitFor();
  await page.getByRole('button', {name:'管理「approval-side」'}).click();
  assert(await page.isDisabled('#side-actions [data-action="archive"]'));
  assert(await page.isDisabled('#side-actions [data-action="delete"]'));
  await page.keyboard.press('Escape');
  assert.equal(await page.evaluate(async ([id, parent]) => {
    try {
      await rpc('session.side.delete', { session_id: id, parent_session_id: parent, confirm: true });
      return 'accepted';
    } catch (error) { return error.code; }
  }, [side.sessionID, a.sessionID]), 'conflict');
  await select(page, b);
  await select(page, a);
  await page.click('#dock-chat');
  await page.click('#side-threads [data-session-id="' + side.sessionID + '"]');
  const restored = await frame();
  await restored.waitForSelector('#approval-panel');
  assert(await restored.isVisible('.mode-button[data-mode-id="build"][aria-pressed="true"]'));
  assert.deepEqual(await panel(restored), side);
  assert.equal(await panel(page), null);
  await restored.click('[data-approval="deny"]');
  await restored.waitForSelector('#prompt-input:enabled');
  await page.locator('.thread-link').filter({ hasText: 'approval-side' }).getByText('已完成').waitFor();
  assert(!existsSync(file('approval-side')));
  assert.deepEqual(decisions, [[a, 'allow_once'], [b, 'deny'], [side, 'deny']].map(([approval, decision]) =>
    ({ session_id: approval.sessionID, approval_request_id: approval.requestID, decision })));
  await peer.close();
  await page.close();
}

async function checkSideManagement(page, parentID, sideID, out) {
  const threads = page.locator('#side-threads');
  const link = page.locator('.thread-link').filter({ hasText: '复核成本' });
  const row = threads.locator('.side-row').filter({ has: page.locator('[data-session-id="' + sideID + '"]') });
  const menu = page.locator('#side-actions');
  const dialog = page.locator('#side-dialog');
  const action = async name => {
    await row.locator('.side-more').click();
    await menu.locator('[data-action="' + name + '"]').click();
  };
  const read = id => page.evaluate(async id => (await rpc('session.read', { session_id: id })).messages, id);
  const main = await read(parentID);
  const child = await read(sideID);
  const side = page.frameLocator('#side-frame iframe');
  await page.locator('#side-toggle').click();
  await side.locator('#prompt-input').fill('保留到恢复');
  await action('rename');
  await dialog.getByLabel('侧聊名称').fill('复核成本');
  await dialog.getByText('保存').click();
  await link.waitFor({state:'attached'});
  await side.locator('#session-title-text').getByText('复核成本', { exact: true }).waitFor();
  await action('archive');
  await link.waitFor({state:'detached'});
  await page.locator('#side-frame iframe').waitFor({state:'detached'});
  await page.reload();
  await page.waitForFunction(id => selectedSessionID() === id, parentID);
  await page.click('#side-toggle');
  assert.equal(await threads.locator('#side-current .side-thread').count(), 2);
  await threads.locator('#side-archive summary').click();
  await row.getByText('已归档', {exact:true}).waitFor();
  await page.screenshot({ path: path.join(out, 'mobile-side-archive.png') });
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await action('archive');
  await link.waitFor({state:'attached'});
  await row.locator('.side-thread').click();
  await side.locator('#prompt-input:enabled').waitFor();
  assert.equal(await side.locator('#prompt-input').inputValue(), '保留到恢复');
  assert.deepEqual(await read(sideID), child);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await action('delete');
  await dialog.getByText('取消').click();
  assert.deepEqual(await read(sideID), child);
  await action('delete');
  await dialog.getByText('确认删除').click();
  await row.waitFor({state:'detached'});
  assert.equal(await link.count(), 0);
  assert.equal(await threads.locator('.side-thread').count(), 2);
  assert.equal(await page.locator('#side-frame iframe').count(), 0);
  assert.deepEqual(await read(parentID), main);
  assert(!await page.evaluate(() => JSON.stringify(localStorage).includes('保留到恢复')));
  await page.reload();
  await page.waitForFunction(id => selectedSessionID() === id, parentID);
  assert.equal(await page.locator('.thread-link').count(), 2);
  await page.locator('.thread-link').filter({ hasText: '有没有其他选择' }).click();
  await side.locator('#conversation').getByText('有没有其他选择？', {exact:true}).waitFor();
  assert(await side.locator('.mode-button[data-mode-id="plan"][aria-pressed="true"]').isVisible());
}

(async () => {
  const root = path.resolve(__dirname, '..');
  const child = spawn(path.join(root, '.venv/bin/python'), ['tests/web_fixture.py', '--gate-compaction', '--approvals'], {
    cwd: root, env: { ...process.env, PYTHONPATH: root }, stdio: ['pipe', 'pipe', 'pipe'],
  });
  let browser;
  let page;
  let stderr = '';
  child.stderr.on('data', data => { stderr += data; });
  try {
    const url = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`Fixture startup timeout: ${stderr}`)), 10000);
      child.stdout.once('data', data => { clearTimeout(timer); resolve(data.toString().trim()); });
      child.once('exit', code => { clearTimeout(timer); reject(new Error(`Fixture exited ${code}: ${stderr}`)); });
    });
    browser = await chromium.launch({ channel: 'chrome', headless: true });
    const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' });
    page = await context.newPage();
    const errors = [];
    const requests = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (request.url().endsWith('/api/rpc')) requests.push(request.postDataJSON());
    });
    let failCatalog = true;
    await page.route('**/api/rpc', async route => {
      if (route.request().postDataJSON().method === 'skills.list' && failCatalog) {
        return route.fulfill({ status: 503, contentType: 'application/json', body: '{}' });
      }
      return route.continue();
    });
    await page.goto(url);
    await page.waitForFunction(() => state.selectedSession && !elements.promptInput.disabled);
    const prompt = page.locator('#prompt-input');
    const menu = page.getByRole('listbox', { name: '快捷命令' });
    await prompt.fill('/');
    await menu.waitFor();
    assert((await menu.getByRole('option').count()) > 1);
    await prompt.fill('/co');
    assert.deepEqual(await menu.locator('code').allTextContents(), ['/compact', '/context']);
    await prompt.press('ArrowDown');
    assert.equal(await prompt.getAttribute('aria-activedescendant'), 'command-option-context');
    await prompt.press('ArrowUp');
    await prompt.dispatchEvent('keydown', { key: 'Enter', isComposing: true });
    assert.equal(await prompt.inputValue(), '/co');
    await prompt.press('Tab');
    assert.equal(await prompt.inputValue(), '/compact ');
    assert(!(await menu.isVisible()));
    await prompt.fill('/comp');
    await prompt.press('Enter');
    assert.equal(await prompt.inputValue(), '/compact ');
    await prompt.fill('/mo');
    await prompt.press('Escape');
    assert(!(await menu.isVisible()));
    assert.equal(await prompt.inputValue(), '/mo');
    await prompt.fill('/mod');
    await prompt.press('Enter');
    const choices = page.locator('#command-choices');
    await choices.waitFor();
    assert.match(await choices.locator('[aria-selected="true"]').innerText(), /scripted-model/);
    await page.keyboard.press('Escape');
    assert.equal(await prompt.inputValue(), '/');
    assert.equal(await prompt.getAttribute('aria-activedescendant'), 'command-option-model');
    await prompt.fill('/mode');
    await prompt.press('Tab');
    await choices.waitFor();
    await page.keyboard.press('ArrowDown');
    assert.equal(await page.locator(':focus').getAttribute('data-value'), 'plan');
    await page.keyboard.press('Tab');
    assert.equal(await page.locator('#mode-selector [aria-pressed="true"]').getAttribute('data-mode-id'), 'plan');
    await prompt.fill('/status');
    await prompt.press('Enter');
    assert(await page.locator('#status-values').isVisible());
    assert.match(await page.locator('#status-values').innerText(), /草稿/);
    assert.match(await page.locator('#status-values').innerText(), /plan/);
    await prompt.fill('/permissions');
    await prompt.press('Enter');
    assert(await choices.locator('[aria-selected="true"]').isVisible());
    await page.keyboard.press('Escape');
    assert(!requests.some(r => r.method.endsWith('.switch')));
    await prompt.fill('解释 /compact');
    assert(!(await menu.isVisible()));
    await prompt.fill('/project/logs/example.txt');
    assert(!(await menu.isVisible()));
    assert(!requests.some(r => ['turn.start', 'context.compact', 'session.create'].includes(r.method)));
    assert.match(await page.locator('#rules-view').innerText(), /尚无规则快照/);
    await page.waitForFunction(() => document.querySelector('#skills-view').textContent.includes('暂不可用'));
    assert.equal(await page.locator('#prompt-input').isEnabled(), true);
    assert.equal(requests.filter(r => r.method === 'session.create').length, 0);
    failCatalog = false;
    await page.locator('#refresh-skills').click();
    await page.waitForFunction(() => document.querySelector('#skills-view').textContent.includes('fixture-review'));
    assert.match(await page.locator('#skills-view').innerText(), /下轮已选 0 项/);
    assert.match(await page.locator('#skills-view').innerText(), /invalid-skill/);
    assert.match(await page.locator('#skills-view').innerText(), /description must/);
    assert.equal(await page.locator('#skills-view img').count(), 0);
    assert(!((await page.locator('#skills-view').innerText()).includes('Workflow body')));
    await page.locator('#refresh-skills').click();
    await page.waitForFunction(() => !document.querySelector('#refresh-skills').disabled);
    assert(requests.filter(r => r.method === 'skills.list').length >= 2);
    for (let i = 0; i < 3; i++) await page.locator('#new-session').click();
    assert.equal(requests.filter(r => r.method === 'session.create').length, 0);
    assert.equal(await page.locator('.session-item').count(), 0);
    const out = path.join(root, '.my-agent/ui-checks');
    mkdirSync(out, { recursive: true });
    const memory = page.locator('#project-memory');
    const note = '<b>提交前运行离线测试</b>';
    await prompt.fill('/mem');
    await prompt.press('Enter');
    await memory.getByText('还没有项目记忆').waitFor();
    await memory.getByLabel('新记忆').fill(note);
    await memory.getByRole('button', { name: '保存记忆' }).click();
    await memory.getByText(note, { exact: true }).waitFor();
    await page.reload();
    await page.waitForFunction(() => state.selectedSession && !elements.promptInput.disabled);
    await memory.locator('summary').click();
    await memory.getByText(note, { exact: true }).waitFor();
    assert.equal(await memory.locator('.memory-row b').count(), 0);
    await memory.getByRole('button', { name: '删除', exact: true }).click();
    await memory.getByRole('button', { name: '取消', exact: true }).click();
    assert(!requests.some(r => r.method === 'memory.delete'));
    await memory.scrollIntoViewIfNeeded();
    await memory.screenshot({ path: path.join(out, 'project-memory.png') });
    await memory.getByRole('button', { name: '删除', exact: true }).click();
    await memory.getByRole('button', { name: '确认删除' }).click();
    await memory.getByText('还没有项目记忆').waitFor();
    assert.deepEqual(requests.filter(r => ['memory.add', 'memory.delete'].includes(r.method)).map(r => r.method),
      ['memory.add', 'memory.delete']);
    assert(!requests.some(r => ['session.create', 'turn.start'].includes(r.method)));
    await memory.locator('summary').click();
    await page.locator('#prompt-input').fill('Unsent draft');
    await page.locator('#new-session').click();
    assert.equal(await page.locator('#prompt-input').inputValue(), 'Unsent draft');
    await page.reload();
    await page.waitForFunction(() => state.selectedSession && !elements.promptInput.disabled);
    assert.equal(await page.locator('.session-item').count(), 0);
    const skillCheckbox = page.getByRole('checkbox', {name:'下轮使用 fixture-review'});
    await skillCheckbox.check();
    await page.locator('#prompt-input').fill('Fix the sample failing test');
    await page.evaluate(() => { startTurn(elements.promptInput.value); startTurn(elements.promptInput.value); });
    await page.waitForFunction(() => !state.sending && state.selectedSession?.message_count === 2);
    assert.equal(requests.filter(r => r.method === 'session.create').length, 1);
    assert.equal(requests.filter(r => r.method === 'turn.start').length, 1);
    assert.deepEqual(requests.find(r => r.method === 'turn.start').params.skills, ['fixture-review']);
    await page.waitForFunction(() => document.querySelector('#loaded-skills').textContent.includes('手动'));
    assert.match(await page.locator('#loaded-skills').innerText(), /fixture-review/);
    assert.equal(await skillCheckbox.isChecked(), false);
    const skillContext = await page.evaluate(async () => (await rpc('context.inspect', {session_id:selectedSessionID()})).context);
    assert(skillContext.breakdown.skill_body_tokens > 0);
    assert.equal(skillContext.skills.loaded[0].reason, 'manual');
    assert.equal(skillContext.skills.loaded[0].sha256.length, 64);
    assert.equal(await page.locator('#session-title-text').innerText(), 'Fix the sample failing test');
    const savedID = await page.evaluate(() => selectedSessionID());
    await page.waitForFunction(() => document.querySelector('#rules-view').dataset.status === 'loaded');
    assert.match(await page.locator('#rules-view').innerText(), /AGENTS.md.*已加载/);
    assert.match(await page.locator('#context-breakdown').innerText(), /Project rules/);
    await page.reload();
    await page.waitForFunction(() => state.selectedSession?.message_count === 2);
    assert.equal(await page.evaluate(() => selectedSessionID()), savedID);
    await page.waitForFunction(() => document.querySelector('#rules-view').dataset.status === 'loaded');
    assert.match(await page.locator('#rules-view').innerText(), /SHA-256/);
    assert.match(await page.locator('#loaded-skills').innerText(), /手动/);
    await page.locator('#new-session').click();
    assert.match(await page.locator('#rules-view').innerText(), /尚无规则快照/);
    assert.match(await page.locator('#loaded-skills').innerText(), /尚无 Skill 快照/);
    await page.locator('#session-title').click();
    await page.locator('#session-title-input').fill('Manual draft title');
    await page.locator('#session-title-input').press('Enter');
    assert.equal(requests.filter(r => r.method === 'session.create').length, 1);
    await page.locator('#prompt-input').fill('Keep my title');
    await page.locator('#send-prompt').click();
    await page.waitForFunction(() => !state.sending && state.selectedSession?.message_count === 2);
    assert.equal(await page.locator('#session-title-text').innerText(), 'Manual draft title');
    await page.locator('#new-session').click();
    await page.locator('.mode-button[data-mode-id="plan"]').click();
    assert.equal(requests.filter(r => r.method === 'mode.switch').length, 0);
    await page.locator('.mode-button[data-mode-id="build"]').click();
    await page.locator('#prompt-input').fill('Retry after a lost creation response');
    const beforeRetry = requests.length;
    let createAttempts = 0;
    await page.route('**/api/rpc', async route => {
      if (route.request().postDataJSON().method !== 'session.create') return route.continue();
      createAttempts += 1;
      if (createAttempts === 1) await route.fetch();
      if (createAttempts <= 2) return route.abort('failed');
      return route.continue();
    });
    await page.locator('#send-prompt').click();
    await page.waitForFunction(() => !state.sending && state.draftCreation !== null);
    assert.equal(await page.locator('#prompt-input').inputValue(), 'Retry after a lost creation response');
    await page.locator('#send-prompt').click();
    await page.waitForFunction(() => !state.sending && state.selectedSession?.message_count === 2);
    const creations = requests.slice(beforeRetry).filter(r => r.method === 'session.create');
    assert.equal(creations.length, 3);
    assert.equal(new Set(creations.map(r => r.request_id)).size, 1);
    assert.equal(await page.evaluate(async () => (await rpc('session.list')).sessions.length), 3);
    await page.locator('#new-session').click();
    await page.locator('#prompt-input').fill('Auto-select fixture skill');
    await page.locator('#send-prompt').click();
    await page.waitForFunction(() => !state.sending && state.selectedSession?.message_count === 4);
    await page.waitForFunction(() => document.querySelector('#loaded-skills').textContent.includes('模型选择'));
    const automaticContext = await page.evaluate(async () => (await rpc('context.inspect', {session_id:selectedSessionID()})).context);
    assert.equal(automaticContext.skills.loaded.length, 1);
    assert.equal(automaticContext.skills.loaded[0].reason, 'model');
    assert(automaticContext.breakdown.skill_body_tokens > 0);
    const automaticSession = await page.evaluate(async () => rpc('session.read', {session_id:selectedSessionID()}));
    const skillResult = JSON.parse(automaticSession.messages.find(message => message.role === 'tool' && message.tool_name === 'load_skill').content);
    assert.equal(skillResult.metadata.body_included, true);
    assert.match(skillResult.stdout, /Workflow body not loaded/);
    assert.equal(skillResult.metadata.skill.sha256, automaticContext.skills.loaded[0].sha256);
    await page.reload();
    await page.waitForFunction(() => state.selectedSession?.message_count === 4 && document.querySelector('#loaded-skills').textContent.includes('模型选择'));
    assert.match(await page.locator('#verification-view').innerText(), /暂无修改或验证记录/);
    // Rendering check only: authoritative projection behavior is covered by Python tests.
    await page.evaluate(() => renderVerification({
      turn_id: `${selectedSessionID()}:1`, status: 'stale',
      changed_files: [{ path: 'src/a-very-long-workspace-relative-filename-for-wrapping.py' }],
      checks: [{ argv: ['python', '-m', 'unittest', 'discover', '-s', 'tests'], cwd: '.',
        status: 'passed', exit_code: 0, finished_at: new Date().toISOString(), freshness: 'stale' }],
      unknown_attempts: [],
    }));
    assert.match(await page.locator('#verification-view').innerText(), /检查后又发生修改/);
    // The lost-response test deliberately raised a toast; let it expire before screenshots.
    await page.locator('#toast').waitFor({ state: 'hidden' });
    await page.locator('#refresh-skills').scrollIntoViewIfNeeded();
    await page.locator('#loaded-skills summary').click();
    await page.locator('#loaded-skills').scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(out, 'desktop.png') });
    for (const width of [1440, 1366, 1280, 1152, 1041, 1024, 900, 768]) {
      await page.setViewportSize({ width, height: 900 });
      assert(await page.locator('.topbar').evaluate(bar => bar.scrollWidth <= bar.clientWidth), 'topbar at ' + width);
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await page.locator('#inspector-toggle').click();
    await page.locator('#loaded-skills').scrollIntoViewIfNeeded();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert(await page.locator('#skills-view').evaluate(el => el.scrollWidth <= el.clientWidth));
    await page.screenshot({ path: path.join(out, 'mobile.png') });
    await page.locator('#inspector-close').click();
    await page.locator('#prompt-input').fill('An unrelated follow-up');
    await page.locator('#send-prompt').click();
    await page.waitForFunction(() => !state.sending && state.selectedSession?.message_count === 6);
    const expiredContext = await page.evaluate(async () => (await rpc('context.inspect', {session_id:selectedSessionID()})).context);
    assert.equal(expiredContext.skills.loaded.length, 0);
    assert.equal(expiredContext.breakdown.skill_body_tokens, 0);
    const turnsBeforeCompact = requests.filter(r => r.method === 'turn.start').length;
    assert(await page.evaluate(() => bootstrap.supportedMethods.includes('context.compact')));
    // Support does not require safe transport replay.
    await page.evaluate(() => { bootstrap.deduplicatedMethods = bootstrap.deduplicatedMethods.filter(m => m !== 'context.compact'); });
    await prompt.fill('/co');
    await menu.waitFor();
    const menuBox = await menu.boundingBox();
    assert(menuBox.x >= 0 && menuBox.x + menuBox.width <= 390 && menuBox.y >= 0);
    await page.screenshot({ path: path.join(out, 'mobile-commands.png') });
    await menu.getByRole('option', { name: /\/compact/ }).click();
    assert.equal(await prompt.inputValue(), '/compact ');
    assert(!requests.some(r => r.method === 'context.compact'));
    const peer = await context.newPage();
    const peerCalls = [];
    peer.on('pageerror', error => errors.push(error.message));
    peer.on('request', r => { if (r.url().endsWith('/api/rpc')) peerCalls.push(r.postDataJSON().method); });
    const sid = await page.evaluate(() => selectedSessionID());
    await peer.goto(url);
    await peer.waitForFunction(id => selectedSessionID() === id && !elements.promptInput.disabled, sid);
    await prompt.fill('/compact 取消样例');
    await page.locator('#send-prompt').click();
    const cancel = peer.getByRole('button', { name: '取消本次压缩' });
    await cancel.waitFor();
    await peer.reload();
    await cancel.waitFor();
    await peer.locator('#composer').screenshot({ path: path.join(out, 'compaction-before-cancel.png') });
    const cancelRequest = peer.waitForRequest(r => r.url().endsWith('/api/rpc') && r.postDataJSON().method === 'context.compact.cancel');
    await cancel.click();
    const old = (await cancelRequest).postDataJSON().params;
    assert.equal(old.session_id, sid);
    assert(old.operation_id);
    try {
      await page.waitForFunction(() => elements.manualCompactionLabel.textContent.includes('正在取消'));
      await peer.reload();
      await peer.waitForFunction(() => elements.manualCompactionLabel.textContent.includes('正在取消'));
      assert(await cancel.isDisabled());
      assert(await page.locator('#send-prompt').isDisabled());
      assert(await peer.locator('#send-prompt').isDisabled());
      await peer.locator('#composer').screenshot({ path: path.join(out, 'compaction-cancelling.png') });
    } finally {
      child.stdin.write('release\n');
    }
    await page.waitForFunction(() => !state.sending && elements.toast.textContent.includes('本次压缩已取消'));
    await peer.waitForFunction(() => elements.manualCompactionStatus.hidden && !elements.promptInput.disabled);
    assert.equal(await peer.evaluate(async () => (await rpc('context.summary', {session_id:selectedSessionID()})).summary.text), '');
    assert(!peerCalls.includes('turn.interrupt'));
    await prompt.fill('/compact ');
    await prompt.focus();
    await page.keyboard.insertText('保留验证证据');
    await page.locator('#send-prompt').click();
    let droppedFinish = false;
    try {
      await page.locator('#manual-compaction-status').waitFor();
      await peer.locator('#manual-compaction-status').waitFor();
      assert.equal(await peer.evaluate(async params => (await rpc('context.compact.cancel', params)).status, old), 'not_active');
      assert(await cancel.isEnabled());
      await peer.route('**/api/events?*', async route => {
        if (droppedFinish) return route.continue();
        const response = await route.fetch();
        const event = response.status() === 200 ? await response.json() : null;
        if (event?.type === 'context.manual_compaction_status' && event.payload.active === false) {
          droppedFinish = true;
          return route.abort('failed');
        }
        return route.fulfill({ response });
      });
      await peer.reload();
      await peer.locator('#manual-compaction-status').waitFor();
      assert(await peer.locator('#send-prompt').isDisabled());
      assert(!(await peer.locator('#stop-turn').isVisible()));
      assert.match(await peer.locator('#status-values').textContent(), /正在压缩历史/);
      await peer.evaluate(async () => { await startTurn('/compact'); await startTurn('not sent'); });
      assert(!peerCalls.some(method => ['context.compact', 'turn.start'].includes(method)));
      assert.equal(await peer.evaluate(async () => (await rpc('context.summary', {session_id:selectedSessionID()})).summary.text), '');
    } finally {
      child.stdin.write('release\n');
    }
    await peer.waitForFunction(() => elements.manualCompactionStatus.hidden && !elements.promptInput.disabled);
    assert(droppedFinish);
    assert.match(await peer.evaluate(async () => (await rpc('context.summary', {session_id:selectedSessionID()})).summary.text), /Offline fixture response/);
    await peer.close();
    await page.waitForFunction(() => !state.sending && elements.toast.textContent.includes('已压缩'));
    assert.equal(requests.filter(r => r.method === 'turn.start').length, turnsBeforeCompact);
    assert.deepEqual(requests.filter(r => r.method === 'context.compact').map(r => r.params.focus), ['取消样例', '保留验证证据']);
    assert.equal(await page.evaluate(() => state.selectedSession.message_count), 6);
    const summaryToggle = page.locator('#history-summary summary');
    const summaryText = page.locator('#history-summary-text');
    const openContext = async () => {
      await prompt.fill('/context');
      await prompt.press('Enter');
      await page.locator('#inspector-close').waitFor();
    };
    assert(!requests.some(r => r.method === 'context.summary'));
    for (const reload of [false, true]) {
      if (reload) {
        await page.reload();
        await page.waitForFunction(() => state.selectedSession?.message_count === 6 && !elements.promptInput.disabled);
      }
      await openContext();
      await summaryToggle.click();
      await page.waitForFunction(() => elements.historySummaryText.textContent.includes('Offline fixture response'));
      assert.match(await summaryText.innerText(), /覆盖最早的 6 条消息/);
      await summaryToggle.click();
      await page.locator('#inspector-close').click();
    }
    assert.equal(requests.filter(r => r.method === 'context.summary').length, 2);
    assert.equal(requests.filter(r => r.method === 'context.compact').length, 2);
    await prompt.fill('/sandbox');
    await prompt.press('Enter');
    assert(await choices.isVisible());
    assert(!(await page.locator('#sandbox-menu-trigger').isVisible()));
    assert.match(await choices.innerText(), /高风险/);
    await page.keyboard.press('Escape');
    assert(!requests.some(r => r.method === 'sandbox.switch'));
    await prompt.fill('/mode');
    await prompt.press('Enter');
    await choices.locator('[data-value="plan"]').click();
    await page.waitForFunction(() => state.selectedSession.mode_id === 'plan');
    assert.deepEqual(requests.filter(r => r.method === 'mode.switch').map(r => r.params.mode_id), ['plan']);
    await prompt.fill('/status');
    await prompt.press('Enter');
    assert(await page.locator('#inspector-close').isVisible());
    assert.match(await page.locator('#status-values').innerText(), /plan/);
    await page.locator('#inspector-close').click();
    assert.equal(requests.filter(r => r.method === 'turn.start').length, turnsBeforeCompact);
    // Hold a real read until after switching to a draft. Its late reply must not leak into the draft.
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    const holdSummary = async route => {
      if (route.request().postDataJSON().method !== 'context.summary') return route.fallback();
      const response = await route.fetch();
      await gate;
      await route.fulfill({ response });
    };
    await page.route('**/api/rpc', holdSummary);
    const isSummaryRead = r => r.url().endsWith('/api/rpc') && r.postDataJSON().method === 'context.summary';
    const started = page.waitForRequest(isSummaryRead);
    await openContext();
    await summaryToggle.click();
    await started;
    await page.locator('#inspector-close').click();
    await prompt.fill('/new');
    await prompt.press('Enter');
    await openContext();
    await summaryToggle.click();
    const finished = page.waitForResponse(r => isSummaryRead(r.request()));
    release();
    await (await finished).finished();
    await page.waitForFunction(() => elements.historySummaryText.textContent === '尚无历史压缩摘要');
    assert.equal(await page.evaluate(() => selectedSessionID()), null);
    await page.unroute('**/api/rpc', holdSummary);
    for (const override of [
      'delete window.__MY_AGENT__.supportedMethods;',
      "window.__MY_AGENT__.supportedMethods = ['context.inspect'];",
    ]) {
      // Keep the real dedup list (including context.compact) to catch accidental fallback.
      await page.route('**/bootstrap.js', async route => {
        const response = await route.fetch();
        await route.fulfill({ response, body: (await response.text()) + '\n' + override });
      });
      await page.reload();
      await page.waitForFunction(() => selectedSessionID() && !elements.promptInput.disabled && state.skillCatalog);
      const before = requests.length;
      await openContext();
      await summaryToggle.click();
      await page.waitForFunction(() => elements.historySummaryText.textContent.includes('请重启服务'));
      await page.locator('#inspector-close').click();
      assert(!requests.slice(before).some(r => r.method === 'context.summary'));
      await prompt.fill('/co');
      const unavailable = menu.getByRole('option', { name: /\/compact/ });
      assert.equal(await unavailable.getAttribute('aria-disabled'), 'true');
      assert.match(await unavailable.innerText(), /请重启服务以启用压缩/);
      await prompt.press('Enter');
      assert.equal(await prompt.inputValue(), '/co');
      assert.match(await page.locator('#toast').innerText(), /请重启服务以启用压缩/);
      await prompt.fill('/compact 保留验证证据');
      await page.locator('#send-prompt').click();
      assert.equal(await prompt.inputValue(), '/compact 保留验证证据');
      assert.match(await page.locator('#toast').innerText(), /请重启服务以启用压缩/);
      await prompt.fill('/mod');
      await prompt.press('Enter');
      await choices.waitFor();
      assert(!requests.slice(before).some(r => ['context.compact', 'turn.start', 'session.create'].includes(r.method)));
      await page.unroute('**/bootstrap.js');
    }
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.reload();
    await page.waitForFunction(() => selectedSessionID() && !elements.promptInput.disabled);
    await page.locator('#new-session').click();
    await prompt.fill('Compare alpha and beta, then discuss gamma');
    await prompt.press('Enter');
    await page.waitForFunction(() => state.selectedSession?.message_count === 2);
    const parentID = await page.evaluate(() => selectedSessionID());
    const origin = page.locator('[data-message-index="0"]');
    const drag = await origin.locator('.message-body').evaluate(el => {
      const range = document.createRange();
      range.setStart(el.firstChild, 18); range.setEnd(el.firstChild, 22);
      const rect = range.getBoundingClientRect();
      return {left: rect.left, right: rect.right, y: rect.top + rect.height / 2};
    });
    await page.mouse.move(drag.left, drag.y);
    await page.mouse.down();
    await page.mouse.move(drag.right, drag.y, {steps: 8});
    await page.mouse.up();
    const beforeSide = requests.length;
    const ask = page.getByRole('button', { name: '在侧边聊天中提问' });
    await ask.waitFor();
    assert.equal(await page.evaluate(() => getSelection().toString()), 'beta');
    await page.screenshot({ path: path.join(out, 'selection-popup.png') });
    await ask.click();
    const side = page.frameLocator('iframe[title="独立侧聊"]');
    await side.getByRole('button', {name:'回到原文'}).waitFor();
    assert.equal(await side.locator('.fork-origin blockquote').innerText(), 'beta');
    const sideMode = id => side.locator('.mode-button[data-mode-id="' + id + '"]');
    assert.equal(await page.evaluate(() => state.selectedSession.mode_id), 'plan');
    assert.deepEqual(await side.locator('.mode-button:visible').evaluateAll(nodes => nodes.map(n => n.dataset.modeId)),
      ['ask', 'plan', 'build']);
    assert.equal(await sideMode('ask').getAttribute('aria-pressed'), 'true');
    await sideMode('plan').click();
    assert.equal(await sideMode('plan').getAttribute('aria-pressed'), 'true');
    await side.locator('#prompt-input').fill('/mode');
    await side.locator('#prompt-input').press('Enter');
    await side.locator('#command-choices [data-value="ask"]').click();
    assert.equal(await sideMode('ask').getAttribute('aria-pressed'), 'true');
    assert(!requests.slice(beforeSide).some(r => r.method === 'session.create'));
    assert(await side.locator('#effort-menu-trigger').isHidden());
    await side.locator('#composer #model-menu-trigger').click();
    await side.locator('#model-menu [data-value="scripted/side-model"]').click();
    await prompt.fill('later parent message');
    await prompt.press('Enter');
    await page.waitForFunction(() => state.selectedSession?.message_count === 4);
    await side.locator('#prompt-input').fill('side-only probe');
    await side.locator('#send-prompt').click();
    await side.locator('#stop-turn').waitFor();
    assert(await side.locator('#model-menu-trigger').isDisabled());
    assert(await side.locator('#composer #permission-menu-trigger').isDisabled());
    assert(await side.locator('#send-prompt').isHidden());
    const fork = requests.slice(beforeSide).find(r => r.method === 'session.create').params;
    assert.equal(fork.mode_id, 'ask');
    assert.equal(fork.model_ref, 'scripted/side-model');
    assert.equal(requests.find(r => r.params?.user_input === 'side-only probe').params.expected_mode_id, 'ask');
    assert(await sideMode('build').isDisabled());
    await page.locator('#dock-context').click();
    assert(!(await page.locator('#side-panel').isVisible()));
    await prompt.fill('parent while side running');
    await prompt.press('Enter');
    await page.waitForFunction(() => state.selectedSession?.message_count === 6);
    assert.match(await page.locator('#conversation').innerText(), /main context clean/);
    child.stdin.end('release\n');
    await page.locator('#dock-chat').click();
    await side.locator('#stop-turn').waitFor({state:'hidden'});
    await side.locator('#conversation .message-assistant .message-body:not(:empty)').last().waitFor();
    assert.match(await side.locator('#conversation').innerText(), /fork verified/);
    assert.equal(await page.locator('#model-menu-value').innerText(), 'scripted-model');
    const parentRead = await page.evaluate(id => rpc('session.read', {session_id:id}), parentID);
    assert.equal(parentRead.session.mode_id, 'plan');
    assert(!JSON.stringify(parentRead.messages).includes('side-only probe'));
    const sideID = await page.evaluate(async id =>
      (await rpc('session.list')).sessions.find(s => s.parent_session_id === id).session_id, parentID);
    assert.notEqual(parentID, sideID);
    await side.getByRole('button', {name:'回到原文'}).click();
    await page.waitForFunction(() => CSS.highlights.get('source-pulse')?.values().next().value?.toString() === 'beta');
    await page.screenshot({ path: path.join(out, 'side-follow-up.png') });
    await page.reload();
    await page.waitForFunction(id => selectedSessionID() === id, parentID);
    await origin.getByRole('button', {name:/↳ side-only probe/}).click();
    await side.getByText('fork verified', {exact:true}).waitFor();
    assert.equal(await side.locator('#model-menu-value').innerText(), 'side-model');
    assert.equal(await sideMode('ask').getAttribute('aria-pressed'), 'true');
    // Another client switches the same session to Build between submit and dispatch.
    const stale = 'keep this read-only question';
    const switchBeforeDispatch = async route => {
      const request = route.request().postDataJSON();
      if (request.method !== 'turn.start' || request.params.user_input !== stale) return route.fallback();
      await page.evaluate(id => rpc('mode.switch', {session_id: id, mode_id: 'build'}), sideID);
      await route.continue();
    };
    await page.route('**/api/rpc', switchBeforeDispatch);
    await side.locator('#prompt-input').fill(stale);
    await side.locator('#send-prompt').click();
    await side.locator('#toast').filter({hasText: '会话模式已变化'}).waitFor();
    await page.unroute('**/api/rpc', switchBeforeDispatch);
    assert.equal(await side.locator('#prompt-input').inputValue(), stale);
    const rejected = await page.evaluate(id => rpc('session.read', {session_id:id}), sideID);
    assert.equal(rejected.session.mode_id, 'build');
    assert(!JSON.stringify(rejected.messages).includes(stale));
    await side.locator('[data-mode-id="build"][aria-pressed="true"]').waitFor();
    await sideMode('ask').click();
    await side.locator('[data-mode-id="ask"][aria-pressed="true"]').waitFor();
    await side.locator('#prompt-input').fill('');
    assert.equal(await page.evaluate(() => state.selectedSession.mode_id), 'plan');
    // The same text supports a second, independent conversation.
    await origin.locator('.message-body').evaluate(el => {
      getSelection().setBaseAndExtent(el.firstChild, 18, el.firstChild, 22);
    });
    await ask.click();
    await side.getByText('beta', {exact:true}).waitFor();
    await page.waitForFunction(() => document.querySelector('#side-frame iframe').contentWindow.location.search.indexOf('session=') < 0);
    await sideMode('plan').click();
    await side.locator('#prompt-input').fill('有没有其他选择？');
    await side.locator('#send-prompt').click();
    await side.getByText('Offline fixture response', {exact:true}).waitFor();
    assert(!await side.getByText('fork verified', {exact:true}).count());
    // Repeated text, non-BMP characters and a selection spanning Markdown nodes.
    const answer = page.locator('[data-message-index="1"] .message-body');
    await answer.evaluate(el => {
      getSelection().setBaseAndExtent(el.querySelector('strong').firstChild, 0, el.querySelector('code').firstChild, 2);
    });
    await ask.click();
    await side.getByText('beta 的 成本', {exact:true}).waitFor();
    assert.equal(await sideMode('ask').getAttribute('aria-pressed'), 'true');
    await side.locator('#prompt-input').fill('成本是怎么算的？');
    await side.locator('#send-prompt').click();
    await side.getByText('只继承到选区末尾。', {exact:true}).waitFor();
    await page.reload();
    await page.waitForFunction(id => selectedSessionID() === id, parentID);
    await page.locator('#dock-chat').click();
    const threads = page.locator('#side-threads');
    assert.equal(await threads.locator('.side-thread').count(), 3);
    await threads.getByText('成本是怎么算的？', {exact: true}).click();
    await page.waitForFunction(() => {
      const r = CSS.highlights.get('source-pulse')?.values().next().value;
      return r?.toString() === 'beta 的 成本' && r.startContainer.parentElement.tagName === 'STRONG';
    });
    await side.getByText('只继承到选区末尾。', {exact:true}).waitFor();
    await page.screenshot({ path: path.join(out, 'linked-side-chats.png') });
    await page.waitForFunction(() => !CSS.highlights.has('source-pulse'));
    // Move the source out of view, without changing the forked transcript.
    await page.setViewportSize({ width: 1440, height: 420 });
    await page.locator('#conversation').evaluate(el => el.scrollTo({top:el.scrollHeight, behavior:'instant'}));
    assert((await origin.boundingBox()).y < 0);
    await threads.getByText('side-only probe', {exact:true}).click();
    assert((await origin.boundingBox()).y >= 0);
    assert(await page.evaluate(() => CSS.highlights.get('source-pulse').priority > CSS.highlights.get('side-links').priority));
    await side.getByText('fork verified', {exact:true}).waitFor();
    assert.equal(await threads.locator('[aria-pressed="true"]').getAttribute('data-session-id'), sideID);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.locator('#side-toggle').click();
    await side.getByText('fork verified', {exact:true}).waitFor();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert(await sideMode('ask').isVisible());
    assert(await side.locator('body').evaluate(el => el.scrollWidth <= el.clientWidth));
    await page.screenshot({ path: path.join(out, 'mobile-side-follow-up.png') });
    await side.getByRole('button', { name: '回到原文' }).click();
    await page.waitForFunction(() => !document.body.classList.contains('inspector-open') &&
      CSS.highlights.get('source-pulse')?.values().next().value?.toString() === 'beta');
    await checkSideManagement(page, parentID, sideID, out);
    await checkApprovals(context, url, errors);
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ passed: true, realModelCalls: 0, checks: ['draft', 'double-send', 'title', 'reload', 'same-id-retry', 'verification', 'project-rules', 'project-memory', 'skill-catalog', 'manual-skill', 'model-skill', 'skill-expiry', 'mobile', 'focused-compact', 'legacy-compact-guard', 'slash-status', 'slash-settings', 'persisted-compact-summary', 'cross-tab-compaction', 'scoped-compaction-cancel', 'linked-side-chat', 'side-modes', 'side-management', 'approval-recovery'], screenshots: out }));
  } catch (error) {
    if (page) console.error(await page.evaluate(() => ({ session: state.selectedSession, toast: elements.toast.textContent, activities: state.activities })));
    const side = page?.frames().find(frame => new URL(frame.url()).pathname === '/side');
    if (side) console.error(await side.evaluate(() => ({ session: state.selectedSession, chat: elements.conversation.innerText,
      error: elements.toast.textContent, activities: state.activities.slice(0, 4) })));
    console.error(stderr);
    throw error;
  } finally {
    if (browser) await browser.close();
    child.kill('SIGTERM');
    await new Promise(resolve => child.exitCode !== null || child.signalCode !== null ? resolve() : child.once('exit', resolve));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
