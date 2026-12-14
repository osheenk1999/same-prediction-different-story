const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const pg = await b.newPage({ viewport: { width: 1400, height: 1700 }, deviceScaleFactor: 2 });
  await pg.goto('file://' + require('path').resolve(__dirname, '../viz/index.html')); await pg.waitForTimeout(1500);
  // teaser: select top group, crop header..views A/B
  const rows = await pg.$$('#va g.r'); await rows[0].click(); await pg.waitForTimeout(400);
  const grid = await pg.$('.grid2'); const gb = await grid.boundingBox();
  await pg.screenshot({ path: __dirname + '/figs/teaser.png', clip: { x: gb.x - 4, y: 10, width: gb.width + 8, height: gb.y + gb.height - 6 } });
  // case study: clear, find patient 636
  await pg.click('#clear'); await pg.waitForTimeout(300);
  const found = await pg.evaluate(() => {
    const tr = [...document.querySelectorAll('#plist tr')].find(r => r.firstChild && r.firstChild.textContent.trim() === '636');
    if (tr) { tr.click(); return true; } return false; });
  console.log('636 found', found);
  await pg.waitForTimeout(400);
  const d = await pg.$$('section.panel'); await d[2].screenshot({ path: __dirname + '/figs/viewD_636.png' });
  await b.close();
})();
