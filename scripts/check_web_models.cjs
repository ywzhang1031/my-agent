// Exercise the real app server and adapter with a scripted directory and SSE chunks.
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { mkdirSync } = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

(async () => {
  const root = path.resolve(__dirname, '..');
  const out = path.join(root, '.my-agent/ui-checks');
  mkdirSync(out, {recursive: true});
  const fixture = spawn('.venv/bin/python', ['tests/web_fixture.py', '--models'], {
    cwd: root, env: {...process.env, PYTHONPATH: root}, stdio: ['ignore', 'pipe', 'inherit'],
  });
  let browser;
  try {
    const url = await new Promise((resolve, reject) => {
      fixture.stdout.once('data', chunk => resolve(chunk.toString().trim()));
      fixture.once('exit', code => reject(new Error('Fixture exited ' + code)));
    });
    browser = await chromium.launch({channel: 'chrome', headless: true});
    const page = await browser.newPage({viewport: {width: 1440, height: 900}});
    const errors = [], calls = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', r => { if (r.url().endsWith('/api/rpc')) calls.push(r.postDataJSON()); });
    await page.goto(url);
    const open = () => page.click('#composer #model-menu-trigger');
    const menu = page.locator('#model-menu');
    const effort = page.locator('#composer #effort-menu-trigger');
    const levels = page.locator('#effort-menu');
    const permissions = page.locator('#composer #permission-menu-trigger');
    const policies = page.locator('#permission-menu');
    const input = page.locator('#prompt-input');
    const checkPopup = async (popup, trigger) => {
      assert(await popup.evaluate(el => {
        const r = el.getBoundingClientRect();
        return r.x >= 0 && r.y >= 0 && r.right <= innerWidth && r.bottom <= innerHeight &&
          (innerHeight <= 500 || r.bottom <= el.closest('#composer').getBoundingClientRect().top) &&
          el.scrollWidth <= el.clientWidth;
      }));
      const r = await popup.boundingBox();
      assert(r.y + r.height <= (await trigger.boundingBox()).y);
    };
    await open();
    await menu.getByText(/已同步/).waitFor();
    assert.match(await menu.innerText(), /DeepSeek-V4.1-Flash/);
    assert.match(await menu.innerText(), /未配置 Key/);
    await menu.locator('#refresh-models').click();
    await page.waitForFunction(() => !state.checkingModels);
    assert(calls.some(r => r.method === 'model.list' && r.params.refresh === 'force'));
    await input.fill('模型参数核对');
    await input.press('ArrowLeft');
    await effort.press('ArrowUp');
    assert(await menu.isHidden());
    assert.equal(await levels.locator(':focus').getAttribute('data-value'), 'high');
    await page.keyboard.press('End');
    await page.keyboard.press('Enter');
    await input.and(page.locator(':focus')).waitFor({timeout: 3000});
    assert.equal(await input.inputValue(), '模型参数核对');
    assert.equal(await input.evaluate(el => el.selectionStart), 5);
    assert.equal(await effort.getAttribute('data-value'), 'max');
    await page.click('#composer [data-mode-id="plan"]');
    await permissions.click();
    await policies.locator('[data-value="accept_edits"]').click();
    assert.equal(await permissions.getAttribute('data-value'), 'accept_edits');
    assert.equal(await input.evaluate(el => el === document.activeElement && el.selectionStart === 5), true);
    assert.equal(await input.inputValue(), '模型参数核对');
    assert(!calls.some(r => r.method.endsWith('.switch')));
    assert(!calls.some(r => r.method === 'session.create' || r.method === 'turn.start'));
    await page.click('#send-prompt');
    await page.getByText('Offline: deepseek-flash / max', {exact: true}).waitFor();
    await page.waitForSelector('#prompt-input:enabled');
    await page.reload();
    await open();
    await menu.getByText(/已同步/).waitFor();
    assert.match(await menu.innerText(), /flash-fixture-build · max/);
    assert.equal(await effort.getAttribute('data-value'), 'max');
    for (const width of [1440, 1100, 390, 320]) {
      await page.setViewportSize({width, height: 740});
      await checkPopup(menu, page.locator('#model-menu-trigger'));
      if (width === 1440 || width === 390) await page.screenshot({path: path.join(out, 'models-' + width + '.png'), animations: 'disabled'});
      await effort.click();
      assert(await menu.isHidden());
      await checkPopup(levels, effort);
      assert.equal(await levels.locator('[aria-selected=true]').getAttribute('data-value'), 'max');
      await page.keyboard.press('Escape');
      assert(await levels.isHidden());
      assert.equal(await page.locator('#composer .mode-button:visible').count(), 3);
      assert(await page.isVisible('#composer [data-mode-id="plan"][aria-pressed="true"]'));
      await permissions.click();
      await checkPopup(policies, permissions);
      assert.equal(await policies.locator('[aria-selected=true]').getAttribute('data-value'), 'accept_edits');
      await page.keyboard.press('Escape');
      assert(await page.locator('.composer-toolbar').evaluate(el => el.scrollWidth <= el.clientWidth));
      if (width === 390) await page.locator('#composer').screenshot({path: path.join(out, 'composer-mobile.png')});
      await open();
    }
    await page.setViewportSize({width: 320, height: 360});
    await checkPopup(menu, page.locator('#model-menu-trigger'));
    await page.setViewportSize({width: 320, height: 740});
    await menu.locator('[data-value="deepseek/deepseek-v4-pro"]').click();
    await page.waitForFunction(() => state.selectedSession.model_id === 'deepseek-v4-pro');
    assert.equal(await effort.getAttribute('data-value'), 'high');
    await page.fill('#prompt-input', '/effort');
    await page.press('#prompt-input', 'Enter');
    await page.click('#command-choices [data-value="none"]');
    await page.waitForFunction(() => state.selectedSession.reasoning_effort === 'none');
    await page.fill('#prompt-input', '不思考');
    await page.click('#send-prompt');
    await page.getByText('Offline: deepseek-v4-pro / none', {exact: true}).waitFor();
    await page.waitForSelector('#prompt-input:enabled');
    const holdSwitch = async route => {
      if (route.request().postDataJSON().method !== 'permission.switch') return route.fallback();
      await switchGate;
      await route.continue();
    };
    let release;
    const switchGate = new Promise(resolve => { release = resolve; });
    await page.route('**/api/rpc', holdSwitch);
    await input.fill('保留草稿');
    await input.press('ArrowLeft');
    await permissions.click();
    await page.keyboard.press('Home');
    await page.keyboard.press('Enter');
    try {
      await page.waitForSelector('#send-prompt:disabled', {timeout: 3000});
      assert(await permissions.isDisabled());
      assert(await page.isDisabled('#composer [data-mode-id="build"]'));
    } finally {
      release();
    }
    await page.waitForSelector('#permission-menu-trigger[data-value="supervised"]:enabled');
    await page.unroute('**/api/rpc', holdSwitch);
    assert.equal(await input.inputValue(), '保留草稿');
    assert(await input.evaluate(el => el === document.activeElement && el.selectionStart === 3));
    assert.deepEqual(calls.filter(c => c.method === 'permission.switch').map(c => c.params.profile_id), ['supervised']);
    await input.fill('');
    await page.setViewportSize({width: 1440, height: 900});
    await page.evaluate(() => openSide({message_index: 0, start: 0, length: 4}));
    const side = page.frameLocator('#side-frame iframe');
    const sideEffort = side.locator('#composer #effort-menu-trigger');
    await sideEffort.click();
    await checkPopup(side.locator('#effort-menu'), sideEffort);
    await page.screenshot({path: path.join(out, 'side-effort.png')});
    await side.locator('#effort-menu [data-value="low"]').click();
    assert.equal(await sideEffort.getAttribute('data-value'), 'low');
    assert.equal(await effort.getAttribute('data-value'), 'none');
    assert(await permissions.isVisible());
    assert(await side.locator('#composer [data-mode-id="ask"][aria-pressed="true"]').isVisible());
    const sidePermissions = side.locator('#composer #permission-menu-trigger');
    assert.equal(await sidePermissions.getAttribute('data-value'), 'supervised');
    await sidePermissions.click();
    await checkPopup(side.locator('#permission-menu'), sidePermissions);
    await side.locator('#permission-menu [data-value="accept_edits"]').click();
    assert.equal(await sidePermissions.getAttribute('data-value'), 'accept_edits');
    assert.equal(await permissions.getAttribute('data-value'), 'supervised');
    assert.equal(calls.filter(r => r.method === 'permission.switch').length, 1);
    assert.equal(calls.filter(r => r.method === 'session.create').length, 1);
    assert.deepEqual(errors, []);
    console.log({passed: true, realModelCalls: 0, widths: [1440, 1100, 390, 320]});
  } finally {
    if (browser) await browser.close();
    fixture.kill('SIGTERM');
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
