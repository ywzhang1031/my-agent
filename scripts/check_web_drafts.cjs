// Offline restart regression: a real browser profile, never a user's browser or Agent.
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright');

const repo = path.resolve(__dirname, '..');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'my-agent-web-test-'));
const errors = [];
let server, browser, page;
let port = 0;
let turns = 0;

async function open(workdir = tmp) {
  server = spawn(path.join(repo, '.venv/bin/python'),
    [path.join(repo, 'tests/web_fixture.py'), '--restartable', String(port)],
    { cwd: workdir, env: { ...process.env, PYTHONPATH: repo }, stdio: ['ignore', 'pipe', 'inherit'] });
  const url = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('fixture startup timeout')), 10000);
    server.stdout.once('data', data => { clearTimeout(timer); resolve(data.toString().trim()); });
    server.once('exit', code => { clearTimeout(timer); reject(new Error('fixture exited: ' + code)); });
  });
  port = new URL(url).port;
  browser = await chromium.launchPersistentContext(path.join(tmp, 'profile'), {
    channel: 'chrome', headless: true, viewport: { width: 1440, height: 820 }, reducedMotion: 'reduce',
  });
  page = browser.pages()[0];
  page.setDefaultTimeout(8000);
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', req => {
    if ((req.url() + (req.postData() || '')).includes('DRAFT_ONLY_')) errors.push('draft on wire');
    if (req.url().endsWith('/api/rpc') && req.postDataJSON().method === 'turn.start') turns++;
  });
  await page.goto(url);
  await page.waitForFunction(() => state.selectedSession && !elements.promptInput.disabled);
  return page.evaluate(() => [location.origin, bootstrap.workspace, bootstrap.instanceID]);
}

async function close() {
  await browser?.close();
  browser = null;
  if (server && server.exitCode === null && server.signalCode === null) {
    server.kill('SIGTERM');
    await once(server, 'exit');
  }
  server = null;
}

async function send(frame, label) {
  await frame.fill('#prompt-input', label + '\n' + 'line of history\n'.repeat(80));
  await frame.click('#send-prompt');
  await frame.getByText('Offline fixture response', { exact: true }).waitFor();
  await frame.waitForFunction(() => !state.sending && !elements.promptInput.disabled);
  assert.equal(await frame.inputValue('#prompt-input'), '');
  return frame.evaluate(() => selectedSessionID());
}

async function mainChat(id) {
  // Do not start a second asynchronous session.read on the already selected chat.
  if (await page.evaluate(() => selectedSessionID()) === id) return;
  await page.locator('.session-row[data-session-id="' + id + '"] .session-item').click();
  await page.waitForFunction(id => selectedSessionID() === id, id);
}

async function sideChat(id, start = 0) {
  const previous = page.frames().find(frame => frame.url().includes('/side?'));
  if (id) {
    await page.click('#dock-chat');
    await page.click('#side-threads [data-session-id="' + id + '"]');
  } else {
    await page.evaluate(start => openSide({ message_index: 0, start, length: 5 }), start);
  }
  if (previous) assert(previous.isDetached());
  const frame = await (await page.waitForSelector('#side-frame iframe')).contentFrame();
  await frame.locator('#prompt-input:enabled').waitFor();
  assert.equal(await frame.evaluate(() => selectedSessionID()), id);
  return frame;
}

async function snapshot(frame) {
  return frame.evaluate(() => {
    const el = elements.promptInput;
    return [el.value, el.selectionStart, el.selectionEnd, el.selectionDirection,
      el.scrollTop, elements.conversation.scrollTop];
  });
}

async function draft(frame, name, offset, top = 0) {
  const text = 'DRAFT_ONLY_' + name + '：𠮷\n' + '正文\n'.repeat(20);
  await frame.fill('#prompt-input', text);
  await frame.evaluate(async ([offset, top]) => {
    const input = elements.promptInput;
    input.setSelectionRange(offset, offset + 3, 'backward');
    input.scrollTop = 32;
    elements.conversation.scrollTo({ top, behavior: 'instant' });
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  }, [offset, top]);
  const result = await snapshot(frame);
  assert.deepEqual(result, [text, offset, offset + 3, 'backward', 32, top]);
  return result;
}

(async () => {
  try {
    const before = await open();
    const a = await send(page, 'alpha bravo');
    const aDraft = await draft(page, 'mainA', 2, 174);
    await page.click('#new-session');
    assert.equal(await page.inputValue('#prompt-input'), '');
    const b = await send(page, 'main B');
    const bDraft = await draft(page, 'mainB', 3, 318);
    await mainChat(a);
    assert.deepEqual(await snapshot(page), aDraft);
    // Two independent sessions and one unsent draft on exactly the same quote.
    let side = await sideChat(null);
    const first = await send(side, 'side one');
    const firstDraft = await draft(side, 'side1', 4, 122);
    side = await sideChat(null);
    assert.equal(await side.inputValue('#prompt-input'), '');
    const second = await send(side, 'side two');
    const secondDraft = await draft(side, 'side2', 5, 217);
    assert.deepEqual(await snapshot(await sideChat(first)), firstDraft);
    assert.deepEqual(await snapshot(await sideChat(second)), secondDraft);
    const unsent = await draft(await sideChat(null), 'quoteAlpha', 6);
    side = await sideChat(null, 6);
    assert.equal(await side.inputValue('#prompt-input'), '');
    const other = await draft(side, 'quoteBravo', 7);
    const latestA = await draft(page, 'mainA', 8, 242);
    await page.click('#new-session');
    const blank = await draft(page, 'new', 9);
    assert.equal(turns, 4);
    await close();
    const after = await open();
    assert.deepEqual(after.slice(0, 2), before.slice(0, 2));
    assert.notEqual(after[2], before[2]);
    await page.click('#new-session');
    assert.deepEqual(await snapshot(page), blank);
    await mainChat(b);
    assert.deepEqual(await snapshot(page), bDraft);
    await mainChat(a);
    assert.deepEqual(await snapshot(page), latestA);
    assert.deepEqual(await snapshot(await sideChat(first)), firstDraft);
    assert.deepEqual(await snapshot(await sideChat(second)), secondDraft);
    await page.click('#dock-context');
    await page.click('#dock-chat');
    assert.deepEqual(await snapshot(await sideChat(first)), firstDraft);
    for (const [quote, expected] of [['alpha', unsent], ['bravo', other]]) {
      await page.locator('#side-threads button:not([data-session-id])').filter({ hasText: quote }).click();
      const frame = await (await page.waitForSelector('#side-frame iframe')).contentFrame();
      await frame.getByText(quote, { exact: true }).waitFor();
      assert.deepEqual(await snapshot(frame), expected);
    }
    const local = page.locator('#side-current .side-row').filter({ hasText: '未发送草稿' });
    await local.filter({ hasText: 'bravo' }).locator('.side-more').click();
    await page.click('#side-actions [data-action="delete"]');
    await page.locator('#side-dialog').getByText('确认删除').click();
    await page.locator('#side-frame iframe').waitFor({state:'detached'});
    assert.equal(await local.count(), 1);
    assert(!await page.evaluate(() => JSON.stringify(localStorage).includes('DRAFT_ONLY_quoteBravo')));
    assert.deepEqual(await snapshot(await sideChat(null)), unsent);
    assert.equal(await page.evaluate(async () => (await rpc('session.list')).sessions.length), 4);
    assert.equal(turns, 4);
    // A rejected turn must preserve the original untrimmed text and caret.
    const block = route => route.request().postDataJSON().method === 'turn.start'
      ? route.fulfill({ status: 400, body: '{}' }) : route.continue();
    await page.route('**/api/rpc', block);
    await page.fill('#prompt-input', '  retry this  ');
    await page.locator('#prompt-input').press('ArrowLeft');
    const retry = await snapshot(page);
    await page.click('#send-prompt');
    await page.waitForFunction(() => !state.sending);
    await page.unroute('**/api/rpc', block);
    await mainChat(b);
    await mainChat(a);
    assert.deepEqual(await snapshot(page), retry);
    await page.click('#send-prompt');
    await page.waitForFunction(() => !state.sending && state.selectedSession.message_count === 4);
    await mainChat(b);
    assert.deepEqual(await snapshot(page), bDraft);
    await mainChat(a);
    assert.equal(await page.inputValue('#prompt-input'), '');
    assert.deepEqual(await snapshot(await sideChat(first)), firstDraft);

    // Exercise the real form handler, intercepting the fake key before it reaches the server.
    let intercepted = false;
    const session = await page.evaluate(() => state.selectedSession);
    await page.route('**/api/rpc', route => {
      if (route.request().postDataJSON().method !== 'provider.credential.set') return route.continue();
      intercepted = true;
      return route.fulfill({ json: { ok: true, result: { session, provider_id: 'scripted' } } });
    });
    assert(await page.evaluate(async () => {
      const fake = 'FAKE_BROWSER_CREDENTIAL';
      state.credentialRequest = { sessionID: selectedSessionID(), providerID: 'scripted' };
      state.selectedSession.pending_turn_id = 'fixture';
      updateControls();
      elements.credentialKey.value = fake;
      elements.credentialKey.dispatchEvent(new Event('input', { bubbles: true }));
      await saveCredential(new Event('submit'));
      const stored = JSON.stringify(localStorage);
      return !elements.credentialKey.value && !stored.includes(fake) && !stored.includes(bootstrap.token);
    }));
    assert(intercepted);
    // Simulate a profile which blocks persistent storage, including inside side frames.
    await page.addInitScript(() => Object.defineProperty(window, 'localStorage', {
      get() { throw new DOMException('blocked', 'SecurityError'); },
    }));
    await page.reload();
    await page.waitForFunction(() => selectedSessionID() && !elements.promptInput.disabled);
    await mainChat(a);
    const temporary = await draft(page, 'volatile', 1, 160);
    assert.match(await page.innerText('#toast'), /仅在当前页面/);
    await mainChat(b);
    assert.equal(await page.inputValue('#prompt-input'), '');
    await mainChat(a);
    assert.deepEqual(await snapshot(page), temporary);
    const temporarySide = await draft(await sideChat(first), 'volatileSide', 3, 100);
    await sideChat(second);
    assert.deepEqual(await snapshot(await sideChat(first)), temporarySide);
    await close();

    // Same origin and profile, different workspace: even the unbound "new" slot is isolated.
    const separate = await open(fs.mkdtempSync(path.join(tmp, 'my-agent-web-test-')));
    assert.equal(separate[0], before[0]);
    assert.notEqual(separate[1], before[1]);
    assert.equal(await page.inputValue('#prompt-input'), '');
    assert(await page.evaluate(() => JSON.stringify(localStorage).includes('DRAFT_ONLY_new')));
    await close();
    const data = path.join(tmp, 'workspace', '.my-agent');
    const files = fs.readdirSync(data, { recursive: true }).map(p => path.join(data, p))
      .filter(p => fs.statSync(p).isFile());
    const traces = files.filter(p => p.endsWith('trace.jsonl'));
    assert.equal(traces.length, 4);
    assert(files.some(p => p.endsWith('agent.sqlite3')));
    for (const file of files) assert(!fs.readFileSync(file).includes('DRAFT_ONLY_'), file);
    assert.deepEqual(errors, []);
    console.log({ passed: true, sameWorkspaceRestarts: 1, workspaceIsolation: true, restoredDrafts: 7, traces: traces.length,
      rejectedTurnRecovered: true, credentialsExcluded: true, storageBlockedFallback: true,
      draftLeaks: 0, realModelCalls: 0 });
  } finally {
    await close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
