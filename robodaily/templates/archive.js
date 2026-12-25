// 往期导航：所有页面都读同一份 /archive.json，旧页面也能看到最新的日期（页面里写死的链接只作无脚本时的后备）
(function () {
  const nav = document.querySelector('nav.arch');
  if (!nav) return;
  const css = `
nav.arch{margin:18px 0 0;padding:12px 14px 10px;background:#fff;border:1px solid var(--line,#e6e3dc);border-radius:14px;display:block;font-size:13px}
.ah{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px}
.ah .t{font-weight:700;color:var(--ink,#1d1d1f);font-size:13.5px;letter-spacing:.3px}
.ah .pn{display:flex;gap:6px}
.ah .pn a,.ah .pn .off{padding:3px 11px;border:1px solid var(--line,#e6e3dc);border-radius:999px;text-decoration:none;color:var(--ink2,#55565b);font-size:12.5px;transition:.15s}
.ah .pn a:hover{border-color:var(--acc,#2f5bd3);color:var(--acc,#2f5bd3)}
.ah .pn .off{opacity:.35;cursor:default}
.aw{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.aw .l,.as .m{font-size:11.5px;font-weight:700;color:var(--ink3,#8a8b90);letter-spacing:.5px;white-space:nowrap}
.aw a{padding:2px 10px;border-radius:999px;background:#fff4e6;color:#c2410c;text-decoration:none;font-weight:600;font-size:12px;border:1px solid transparent}
.aw a.cur{background:#c2410c;color:#fff}
.as{display:flex;align-items:flex-end;gap:5px;overflow-x:auto;scrollbar-width:thin;padding:2px 2px 6px;scroll-behavior:smooth;
  -webkit-mask-image:linear-gradient(90deg,#000 92%,transparent);mask-image:linear-gradient(90deg,#000 92%,transparent)}
.as .m{align-self:center;padding:0 4px 0 8px;border-left:1px solid var(--line,#e6e3dc);margin-left:3px}
.as .m:first-child{border-left:0;margin-left:0;padding-left:0}
.as a{flex:0 0 auto;width:44px;padding:5px 0 4px;border-radius:10px;text-align:center;text-decoration:none;color:var(--ink,#1d1d1f);border:1px solid transparent;transition:.15s}
.as a b{display:block;font:700 16px/1.15 Inter,system-ui,sans-serif}
.as a i{display:block;font-style:normal;font-size:10.5px;color:var(--ink3,#8a8b90);margin-top:1px}
.as a:hover{background:var(--acc2,#e8eefc)}
.as a.cur{background:var(--acc-solid,var(--acc,#2f5bd3));color:#fff;box-shadow:0 3px 10px rgba(47,91,211,.3)}
.as a.cur i{color:rgba(255,255,255,.85)}
@media screen{[data-theme=dark] nav.arch{background:var(--card,#161b22)}
[data-theme=dark] .aw a{background:rgba(219,109,40,.15);color:#f0883e}
[data-theme=dark] .aw a.cur{background:#bd561d;color:#fff}}`;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);

  const WD = { zh: ['周日', '周一', '周二', '周三', '周四', '周五', '周六'], en: ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'] };
  const both = (z, e) => `<span lang="zh">${z}</span><span lang="en">${e}</span>`;
  const path = location.pathname;
  const md = path.match(/\/(\d{4}-\d\d-\d\d)\//), mw = path.match(/\/weekly\/(\d{4}-W\d\d)\//);

  fetch('/archive.json', { cache: 'no-cache' }).then(r => r.json()).then(A => {
    const days = A.days || [], weeks = A.weeks || [];
    if (!days.length) return;
    const cur = md ? md[1] : (mw ? null : days[0]);   // 首页 = 最新一期
    const curW = mw ? mw[1] : null;
    let h = '';
    // 标题 + 上一期 / 下一期
    const i = cur ? days.indexOf(cur) : -1;
    const older = i >= 0 && i < days.length - 1 ? days[i + 1] : null, newer = i > 0 ? days[i - 1] : null;
    const pn = (d, z, e) => d ? `<a href="/${d}/">${both(z, e)}</a>` : `<span class="off">${both(z, e)}</span>`;
    h += `<div class="ah"><span class="t">${both('往期', 'Archive')}</span><span class="pn">${i >= 0 ? pn(older, '‹ 上一期', '‹ Older') + pn(newer, '下一期 ›', 'Newer ›') : ''}</span></div>`;
    if (weeks.length) {
      h += `<div class="aw"><span class="l">${both('周刊', 'WEEKLY')}</span>` +
        weeks.slice(0, 8).map(w => `<a href="/weekly/${w}/"${w === curW ? ' class="cur"' : ''}>${w.slice(5)}</a>`).join('') + '</div>';
    }
    h += '<div class="as">';
    let lastM = '';
    for (const d of days.slice(0, 60)) {
      const m = d.slice(0, 7);
      if (m !== lastM) {
        const mm = +d.slice(5, 7);
        h += `<span class="m">${both(mm + ' 月', new Date(d + 'T00:00:00Z').toLocaleString('en', { month: 'short', timeZone: 'UTC' }).toUpperCase())}</span>`;
        lastM = m;
      }
      const wd = new Date(d + 'T00:00:00Z').getUTCDay();
      h += `<a href="/${d}/"${d === cur ? ' class="cur" aria-current="page"' : ''} title="${d}"><b>${+d.slice(8)}</b><i>${both(WD.zh[wd], WD.en[wd])}</i></a>`;
    }
    h += '</div>';
    nav.innerHTML = h;
    const c = nav.querySelector('.as a.cur');
    if (c) { const s = nav.querySelector('.as'); s.style.scrollBehavior = 'auto'; s.scrollLeft = c.offsetLeft - s.offsetLeft - s.clientWidth / 2 + c.clientWidth / 2; s.style.scrollBehavior = ''; }
  }).catch(() => {});
})();
