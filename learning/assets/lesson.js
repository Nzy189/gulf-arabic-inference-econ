/* Shared lesson widgets: quiz, numeric check, token viewer, reveal. Plain script so file:// works. */
function quiz(el, items) {
  let done = 0, right = 0;
  const score = document.createElement('p');
  score.className = 'note';
  score.setAttribute('aria-live', 'polite');
  items.forEach((it, n) => {
    const f = document.createElement('fieldset');
    f.className = 'q';
    f.innerHTML = '<legend></legend><div class="opts"></div><div class="fb" aria-live="polite"></div>';
    f.querySelector('legend').textContent = (n + 1) + '. ' + it.q;
    const fb = f.querySelector('.fb');
    let tried = false;
    it.opts.forEach((text, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = text;
      b.onclick = () => {
        const ok = i === it.answer;
        b.classList.add(ok ? 'right' : 'wrong');
        fb.className = 'fb ' + (ok ? 'ok' : 'no');
        fb.textContent = (ok ? '对。' : '再想想。') + it.why[i];
        if (!tried) { tried = true; done++; if (ok) right++; }
        if (ok) f.querySelectorAll('button').forEach(x => { x.disabled = true; });
        score.textContent = '已答 ' + done + ' / ' + items.length + '，一次答对 ' + right + ' 题。';
      };
      f.querySelector('.opts').append(b);
    });
    el.append(f);
  });
  el.append(score);
}

function numberCheck(el, answer, tol, okText, hint) {
  const input = el.querySelector('input'), fb = el.querySelector('.fb');
  const run = () => {
    const v = parseFloat(input.value.replace(',', '.'));
    const ok = Math.abs(v - answer) <= tol;
    fb.className = 'fb ' + (ok ? 'ok' : 'no');
    fb.textContent = isNaN(v) ? '先填一个数。' : ok ? okText : hint;
  };
  el.querySelector('button').onclick = run;
  input.onkeydown = e => { if (e.key === 'Enter') run(); };
}

function tokenViewer(el, data) {
  let m = 0, s = 0;
  const row = (label, names, pick) => {
    const d = document.createElement('div');
    d.className = 'tabs';
    d.setAttribute('role', 'group');
    d.setAttribute('aria-label', label);
    names.forEach((name, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = name;
      b.onclick = () => { pick(i); draw(); };
      d.append(b);
    });
    el.append(d);
    return d;
  };
  const md = row('选模型', data.models, i => { m = i; });
  const sd = row('选句子', data.en.map((x, i) => '第 ' + (i + 1) + ' 句'), i => { s = i; });
  const out = document.createElement('div');
  out.setAttribute('aria-live', 'polite');
  el.append(out);
  const chips = (list, rtl) => {
    const d = document.createElement('div');
    d.className = 'chips';
    if (rtl) { d.dir = 'rtl'; d.lang = 'ar'; }
    list.forEach(t => {
      const x = document.createElement('span');
      x.textContent = t.trim();
      d.append(x);
    });
    return d;
  };
  const head = (t, n) => {
    const p = document.createElement('p');
    const c = document.createElement('span');
    c.className = 'count';
    c.textContent = n + ' 个 token';
    p.append(t + ' ', c);
    return p;
  };
  function draw() {
    [...md.children].forEach((b, i) => b.setAttribute('aria-pressed', i === m));
    [...sd.children].forEach((b, i) => b.setAttribute('aria-pressed', i === s));
    const en = data.en[s], ar = data.ar[m][s];
    out.replaceChildren(head('英语', en.length), chips(en), head('阿语', ar.length), chips(ar, true));
  }
  draw();
}

function reveal(btn, target) {
  btn.onclick = () => { target.hidden = false; btn.hidden = true; };
}
