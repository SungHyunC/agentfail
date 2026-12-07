/* Presenter shell for the single-file HTML deck: fits the 1920x1080 stage to the window, keyboard, click and
   swipe navigation, fullscreen, slide animations that replay on every visit, and the demo slide's replay.
   Keys: Right/Space/PageDown next, Left/PageUp previous, Home/End, F fullscreen, R restarts the demo. */
(function () {
  'use strict';

  var stage = document.getElementById('stage');
  var slides = Array.prototype.filter.call(stage.children, function (el) { return el.tagName === 'SECTION'; });
  var hud = document.getElementById('hud');
  var hudN = document.getElementById('hud-n');
  var hint = document.getElementById('hint');
  var cur = -1;

  function fit() {
    var s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    stage.style.transform = 'scale(' + s + ')';
  }

  // Python-style rounding of token counts (610,252.5 -> 610,252), as the CLI prints them.
  function fmt(x) { return Math.floor(x + 0.5 - 1e-9).toLocaleString('en-US'); }

  function countUp(el, sec) {
    var fin = el.getAttribute('data-final');
    if (fin === null) { fin = el.textContent; el.setAttribute('data-final', fin); }
    var m = /^(\D*)(\d[\d,]*)(.*)$/.exec(fin);
    if (!m) return;
    var target = parseInt(m[2].replace(/,/g, ''), 10);
    var t0 = performance.now();
    (function tick(now) {
      var p = Math.min(1, (now - t0) / 1200);
      if (p >= 1 || !sec.classList.contains('active')) { el.textContent = fin; return; }
      el.textContent = m[1] + Math.round(target * (1 - Math.pow(1 - p, 3))).toLocaleString('en-US') + m[3];
      requestAnimationFrame(tick);
    })(t0);
  }

  function restartSvg(sec) {
    Array.prototype.forEach.call(sec.querySelectorAll('svg'), function (s) {
      try { s.setCurrentTime(0); s.unpauseAnimations(); } catch (e) { /* no animation timeline */ }
    });
  }

  var Demo = (function () {
    var sec = document.getElementById('demo');
    var dataEl = document.getElementById('demo-data');
    var noop = { enter: function () {}, leave: function () {}, next: function () { return false; }, render: function () {} };
    if (!sec || !dataEl) return noop;
    var D = JSON.parse(dataEl.textContent);
    var steps = D.steps, N = steps.length, cpt = D.chars_per_token;
    var totalChars = steps[N - 1].cum_chars;
    var checks = Object.keys(D.scores).map(Number)
      .filter(function (c) { return D.thresholds[c] !== undefined; })
      .sort(function (a, b) { return a - b; });
    var stopAt = null;
    for (var q = 0; q < checks.length; q++) {
      if (D.scores[checks[q]] > D.thresholds[checks[q]]) { stopAt = checks[q]; break; }
    }
    var stopChars = stopAt ? steps[stopAt - 1].cum_chars : totalChars;
    var savedPct = Math.round((1 - stopChars / totalChars) * 100);

    function $(id) { return document.getElementById(id); }
    var lines = $('demo-lines'), btn = $('demo-start');
    var stripS = $('strip-steps'), stripT = $('strip-tokens'), savedLbl = $('saved-lbl');
    var vSteps = $('v-steps'), vTok = $('v-tokens');
    var kMon = $('k-mon'), kMonCap = $('k-mon-cap'), kTok = $('k-tok'), kTokCap = $('k-tok-cap');

    // Step strip: one cell per step. Token strip: one cell per step, as wide as that step's share of the tokens.
    var cellsS = [], cellsT = [], markS = null, markT = null, prevChars = 0;
    steps.forEach(function (s) {
      var c = document.createElement('div');
      c.className = 'cell';
      stripS.appendChild(c);
      cellsS.push(c);
      var t = document.createElement('div');
      t.className = 'tcell';
      t.style.width = ((s.cum_chars - prevChars) / totalChars * 100).toFixed(3) + '%';
      stripT.insertBefore(t, savedLbl);
      cellsT.push(t);
      prevChars = s.cum_chars;
      if (s.i === stopAt) {
        markS = document.createElement('div');
        markS.className = 'smark';
        c.appendChild(markS);
        markT = document.createElement('div');
        markT.className = 'smark';
        t.appendChild(markT);
      }
    });
    savedLbl.style.left = 'calc(' + (stopChars / totalChars * 100).toFixed(2) + '% + 8px)';
    savedLbl.textContent = savedPct + '% 절약';
    $('k-saved').textContent = savedPct + '%';
    $('k-saved-cap').textContent = N + '스텝 중 ' + stopAt + '스텝에서 멈췄다';

    function pad(s, n) { s = String(s); while (s.length < n) s += ' '; return s; }
    function lpad(s, n) { s = String(s); while (s.length < n) s = ' ' + s; return s; }
    function cut(s, n) { return s.length > n ? s.slice(0, n - 1) + '…' : s; }

    function line(segs, cls) {
      var p = document.createElement('p');
      p.className = 'tl' + (cls ? ' ' + cls : '');
      segs.forEach(function (sg) {
        if (sg[1]) {
          var sp = document.createElement('span');
          sp.className = sg[1];
          sp.textContent = sg[0];
          p.appendChild(sp);
        } else {
          p.appendChild(document.createTextNode(sg[0]));
        }
      });
      lines.appendChild(p);
      lines.scrollTop = lines.scrollHeight;
      return p;
    }

    function stepLine(s, ghost) {
      var segs = [[lpad(s.i, 3) + '  ' + pad(s.type, 7) + ' ' + pad(cut(s.cmd, 46), 46), '']];
      if (s.err) segs.push(['  error', 'tl-err']);
      if (s.tf) segs.push(['  tests failed', 'tl-err']);
      if (s.tp) segs.push(['  tests passed', 'tl-ok']);
      line(segs, ghost ? 'ghost' : '');
    }

    function mark(j, ghost) {
      var s = steps[j];
      var cls = (ghost ? ' after' : ' done') + (s.err || s.tf ? ' err' : '');
      cellsS[j].className = 'cell' + cls;
      cellsT[j].className = 'tcell' + cls;
    }

    function monitor(c) {
      var p = D.scores[c], t = D.thresholds[c], stop = p > t;
      line([['     monitor after ' + c + ' steps: P(fail) = ' + p.toFixed(2) + '  threshold ' + t.toFixed(2) + '  -> ', ''],
            [stop ? 'STOP' : 'continue', stop ? 'tl-ok' : '']], 'mon');
      kMon.textContent = p.toFixed(2) + (stop ? ' > ' : ' < ') + t.toFixed(2);
      kMon.classList.toggle('hit', stop);
      kMonCap.textContent = c + '스텝: ' + (stop ? '기준을 넘어 멈춘다' : '기준 아래라 계속');
      if (stop) {
        if (markS) markS.classList.add('on');
        if (markT) markT.classList.add('on');
        kTok.classList.add('hit');
        sec.classList.add('stopped');
      }
    }

    var ev = [], idx = 0, timer = 0, state = 'idle';

    function plan() {
      ev = [];
      function at(dt, fn) { ev.push([dt, fn]); }
      at(0, function () { var c = lines.querySelector('.caret'); if (c) c.parentNode.removeChild(c); });
      at(250, function () { line([['Run ' + D.run_id, 'tl-b']]); });
      at(200, function () { line([['  issue ' + D.instance_id + ' | ' + N + ' steps logged | outcome hidden', '']], 'tl-soft'); });
      at(200, function () { line([['  model ' + D.model + ' | stop when P(fail) > threshold', '']], 'tl-soft'); });
      var stopped = false;
      steps.forEach(function (s, j) {
        var ghost = stopped;
        at(ghost ? 70 : 420, function () {
          stepLine(s, ghost);
          mark(j, ghost);
          if (ghost) {
            kTokCap.textContent = '끝까지 뒀다면 ' + fmt(s.cum_chars / cpt);
          } else {
            vSteps.textContent = s.i + ' / ' + N;
            vTok.textContent = Math.round(s.cum_chars / totalChars * 100) + '%';
            kTok.textContent = fmt(s.cum_chars / cpt);
          }
        });
        if (!ghost && D.scores[s.i] !== undefined && D.thresholds[s.i] !== undefined) {
          var stopHere = D.scores[s.i] > D.thresholds[s.i];
          at(380, function () { monitor(s.i); });
          if (stopHere) {
            stopped = true;
            at(1500, function () { line([['     ... the monitor would stop here; what the agent did next:', '']], 'tl-dim'); });
          } else {
            at(450, function () {});
          }
        }
      });
      at(450, function () {
        line([['', '']]);
        line([['  Outcome: ', ''], [D.resolved ? 'RESOLVED' : 'FAILED', D.resolved ? 'tl-ok' : 'tl-err']]);
      });
      at(300, function () { line([['  tokens (estimate): ' + fmt(totalChars / cpt) + ' for the whole run', '']]); });
      at(300, function () {
        if (stopAt) {
          line([['  stopped after ' + stopAt + ' steps: ' + fmt(stopChars / cpt) + ' tokens used - ', ''],
                [savedPct + '% of its tokens saved', 'tl-ok']]);
        }
        kTokCap.textContent = '끝까지 뒀다면 ' + fmt(totalChars / cpt);
        savedLbl.classList.add('on');
        sec.classList.remove('running');
        sec.classList.add('done');
        state = 'done';
      });
    }

    function tick() {
      if (idx >= ev.length) return;
      ev[idx++][1]();
      if (idx < ev.length) timer = setTimeout(tick, ev[idx][0]);
    }

    function reset() {
      clearTimeout(timer);
      ev = [];
      idx = 0;
      state = 'idle';
      sec.classList.remove('running', 'stopped', 'done');
      lines.textContent = '';
      var p = line([['$ python -m agentfail replay --pick caught', '']], 'tl-soft');
      var caret = document.createElement('span');
      caret.className = 'caret';
      p.appendChild(caret);
      cellsS.forEach(function (c) { c.className = 'cell'; });
      cellsT.forEach(function (c) { c.className = 'tcell'; });
      if (markS) markS.classList.remove('on');
      if (markT) markT.classList.remove('on');
      savedLbl.classList.remove('on');
      vSteps.textContent = '0 / ' + N;
      vTok.textContent = '0%';
      kMon.textContent = '–';
      kMon.classList.remove('hit');
      kMonCap.textContent = '5스텝마다 실패 확률을 기준과 비교';
      kTok.textContent = '0';
      kTok.classList.remove('hit');
      kTokCap.textContent = '스텝이 쌓일수록 문맥이 길어진다';
    }

    function start() {
      reset();
      plan();
      state = 'running';
      sec.classList.add('running');
      timer = setTimeout(tick, ev[0][0]);
    }

    function finish() {
      clearTimeout(timer);
      while (idx < ev.length) ev[idx++][1]();
      lines.scrollTop = lines.scrollHeight;
    }

    btn.addEventListener('click', function (e) {
      e.stopPropagation();
      btn.blur();
      if (state === 'idle') start();
    });

    reset();
    return {
      enter: function (mode) { if (mode === 'done') { start(); finish(); } else { reset(); } },
      leave: function () { clearTimeout(timer); },
      next: function () {
        if (state === 'idle') { start(); return true; }
        if (state === 'running') { finish(); return true; }
        return false;
      },
      render: function () { if (state !== 'done') { if (state === 'idle') start(); finish(); } },
      state: function () { return state; }
    };
  })();

  var hudTimer = 0;
  function flashHud() {
    hud.classList.add('on');
    clearTimeout(hudTimer);
    hudTimer = setTimeout(function () { hud.classList.remove('on'); }, 1600);
  }

  function show(i, dir) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    if (i === cur) return;
    var old = slides[cur];
    if (old) {
      old.classList.remove('active');
      if (old.id === 'demo') Demo.leave();
    }
    cur = i;
    var sec = slides[cur];
    sec.classList.add('active');
    restartSvg(sec);
    Array.prototype.forEach.call(sec.querySelectorAll('.n'), function (el) { countUp(el, sec); });
    if (sec.id === 'demo') Demo.enter(dir < 0 ? 'done' : 'idle');
    hudN.textContent = (cur + 1) + ' / ' + slides.length;
    try { history.replaceState(null, '', '#' + (cur + 1)); } catch (e) { /* some file:// pages refuse */ }
  }

  function next() {
    if (slides[cur].id === 'demo' && Demo.next()) return;
    show(cur + 1, 1);
  }

  function prev() { show(cur - 1, -1); }

  function toggleFull() {
    var d = document, el = d.documentElement;
    if (!d.fullscreenElement) {
      if (el.requestFullscreen) el.requestFullscreen().catch(function () {});
    } else if (d.exitFullscreen) {
      d.exitFullscreen();
    }
  }

  document.addEventListener('keydown', function (e) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    var k = e.key;
    if (k === 'ArrowRight' || k === 'ArrowDown' || k === 'PageDown' || k === ' ' || k === 'Enter') next();
    else if (k === 'ArrowLeft' || k === 'ArrowUp' || k === 'PageUp' || k === 'Backspace') prev();
    else if (k === 'Home') show(0, -1);
    else if (k === 'End') show(slides.length - 1, -1);
    else if (k === 'f' || k === 'F') toggleFull();
    else if ((k === 'r' || k === 'R') && slides[cur].id === 'demo') Demo.enter('idle');
    else return;
    e.preventDefault();
    flashHud();
  });

  document.addEventListener('click', function (e) {
    if (e.target.closest && e.target.closest('a, button')) return;
    if (e.clientX < window.innerWidth * 0.25) prev(); else next();
    flashHud();
  });

  var touchX = null;
  document.addEventListener('touchstart', function (e) { touchX = e.touches[0].clientX; }, { passive: true });
  document.addEventListener('touchend', function (e) {
    if (touchX === null) return;
    var dx = e.changedTouches[0].clientX - touchX;
    touchX = null;
    if (Math.abs(dx) > 60) { if (dx < 0) next(); else prev(); }
  }, { passive: true });

  var cursorTimer = 0;
  document.addEventListener('mousemove', function () {
    document.body.classList.remove('nocursor');
    clearTimeout(cursorTimer);
    cursorTimer = setTimeout(function () { document.body.classList.add('nocursor'); }, 2500);
  });

  window.addEventListener('beforeprint', function () {
    Demo.render();
    Array.prototype.forEach.call(stage.querySelectorAll('svg'), function (s) {
      try { s.pauseAnimations(); s.setCurrentTime(60); } catch (e) { /* no animation timeline */ }
    });
  });
  window.addEventListener('afterprint', function () { restartSvg(slides[cur]); });

  function fromHash() {
    var h = parseInt((location.hash || '').slice(1), 10);
    return isNaN(h) ? 0 : h - 1;
  }

  window.addEventListener('resize', fit);
  window.addEventListener('hashchange', function () { show(fromHash(), 1); });
  fit();
  show(fromHash(), 1);
  if (hint) {
    hint.classList.add('on');
    setTimeout(function () { hint.classList.remove('on'); }, 5000);
  }
  window.deck = { show: show, next: next, prev: prev, demo: Demo, count: slides.length };
})();
