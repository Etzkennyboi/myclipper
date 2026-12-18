(function () {
  'use strict';
  var state = {};
  var root = document.getElementById('stage');
  var K = window.ACSvgKit;
  var FONT = "'PoppinsBlack', 'Poppins', 'Arial Black', sans-serif";
  var esc = K.esc;
  var clamp01 = K.clamp01;
  var easeOutCubic = K.easeOutCubic;
  var cueText = K.cueText;
  var momentStart = K.momentStart;
  var momentEnd = K.momentEnd;

  var POWER_WORDS = {
    grand: 1, slam: 1, song: 1, notes: 1, king: 1, man: 1, father: 1,
    nothing: 1, everything: 1, matters: 1, significant: 1, significance: 1,
    paralyzed: 1, stole: 1, never: 1, always: 1, truth: 1, fear: 1,
    love: 1, hate: 1, kill: 1, dead: 1, die: 1, life: 1, real: 1,
    power: 1, money: 1, win: 1, lose: 1, fail: 1, failure: 1, success: 1,
    broke: 1, secret: 1, crazy: 1, wrong: 1, right: 1, stop: 1, start: 1,
    superintelligence: 1, solved: 1, complicated: 1, arriving: 1, danger: 1
  };

  function cleanKey(w) {
    return String(w || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  }

  function parseToken(rawTok) {
    var s = String(rawTok || '').trim();
    var marked = false;
    if (s.indexOf('*') !== -1) {
      marked = true;
      s = s.replace(/\*/g, '');
    }
    s = s.replace(/[.,!?;:"()]+$/g, '').replace(/^["(]+/g, '');
    return { text: s, marked: marked };
  }

  function splitIntoBeats(raw, t0, t1) {
    var parts = String(raw || '').trim().split(/\s+/).filter(Boolean);
    var parsed = [];
    for (var i = 0; i < parts.length; i++) {
      var tok = parseToken(parts[i]);
      if (tok.text) parsed.push(tok);
    }
    if (!parsed.length) return [];

    // Keep tight 1-4 word cues intact on their exact word-aligned timestamps!
    if (parsed.length <= 4) {
      return [{ tokens: parsed, t0: t0, t1: t1, idx: 0 }];
    }

    var beats = [];
    var cur = [];
    var curLen = 0;
    for (var idx = 0; idx < parsed.length; idx++) {
      var tk = parsed[idx];
      if (cur.length && (cur.length >= 3 || (curLen + 1 + tk.text.length > 18 && cur.length >= 2))) {
        beats.push(cur);
        cur = [];
        curLen = 0;
      }
      cur.push(tk);
      curLen += tk.text.length + (cur.length > 1 ? 1 : 0);
    }
    if (cur.length) beats.push(cur);

    if (beats.length >= 2 && beats[beats.length - 1].length === 1) {
      var prev = beats[beats.length - 2];
      var last = beats[beats.length - 1];
      if (prev.length >= 3) {
        last.unshift(prev.pop());
      } else {
        prev.push(last[0]);
        beats.pop();
      }
    }

    var totalDur = Math.max(0.25, t1 - t0);
    var totalWords = parsed.length;
    var out = [];
    var cursor = t0;
    for (var k = 0; k < beats.length; k++) {
      var dur = totalDur * (beats[k].length / totalWords);
      out.push({
        tokens: beats[k],
        t0: cursor,
        t1: k === beats.length - 1 ? t1 : cursor + dur,
        idx: k
      });
      cursor += dur;
    }
    return out;
  }

  function pickHighlightMask(tokens) {
    var hasExplicit = false;
    for (var i = 0; i < tokens.length; i++) {
      if (tokens[i].marked) { hasExplicit = true; break; }
    }
    var mask = [];
    for (var j = 0; j < tokens.length; j++) {
      var isNumOrMoney = /\d/.test(tokens[j].text);
      mask.push(hasExplicit ? !!tokens[j].marked : (!!POWER_WORDS[cleanKey(tokens[j].text)] || isNumOrMoney));
    }
    return mask;
  }

  // Build native SVG <tspan> sequence with big/small contrast (1.22x on power words)
  // and crisp word-by-word active karaoke brightness (upcoming words 0.72 -> spoken 1.0).
  function buildTspans(upperWords, mask, mode, redFill, baseFontSz, bigFontSz, activeWordIdx) {
    var out = '';
    for (var i = 0; i < upperWords.length; i++) {
      var isRed = !!mask[i];
      var isSpoken = i <= activeWordIdx;
      var sz = isRed ? bigFontSz : baseFontSz;
      var fill = '#FFFFFF';
      var op = isSpoken ? '1' : '0.72';

      if (mode === 'white_only') {
        fill = isRed ? 'none' : '#FFFFFF';
        op = isSpoken ? '1' : '0.45';
      } else if (mode === 'red_only') {
        fill = isRed ? redFill : 'none';
        op = isSpoken ? '1' : '0.45';
      } else {
        fill = isRed ? redFill : '#FFFFFF';
      }
      out += '<tspan font-size="' + sz + '" fill="' + fill + '" fill-opacity="' + op + '">'
        + esc(upperWords[i]) + '</tspan>';
      if (i < upperWords.length - 1) {
        // Non-breaking space (\u00A0) is never collapsed by SVG/Chromium between mixed font-size tspans
        out += '<tspan font-size="' + baseFontSz + '" fill-opacity="0">\u00A0</tspan>';
      }
    }
    return out;
  }

  window.setData = function (fill) { state = fill || {}; };

  window.renderFrame = function (tSeconds) {
    var t = Number(tSeconds) || 0;
    var lang = state.audience_language || 'en';
    var moment = window.ACTemplate ? window.ACTemplate.momentAt(state, t) : null;
    var raw = cueText(moment, lang);

    var vars = state.vars || {};
    var redCore = (typeof vars.accent_color === 'string' && vars.accent_color && vars.accent_color !== '#FF2E3B')
      ? vars.accent_color
      : '#FF3D3D';
    var fScale = ({ S: 0.88, M: 1.0, L: 1.14 })[String(vars.font_scale || 'M').toUpperCase()] || 1.0;

    var capD = 'NEON_IDLE';
    var svg = '<defs>';
    // Clean outer-only white halo (razor-sharp letter edges)
    svg += '<filter id="wBloom" x="-50%" y="-140%" width="200%" height="380%">'
      + '<feGaussianBlur in="SourceAlpha" stdDeviation="14" result="wOuter"/>'
      + '<feFlood flood-color="#FFFFFF" flood-opacity="0.38" result="wcOuter"/>'
      + '<feComposite in="wcOuter" in2="wOuter" operator="in" result="wgOuter"/>'
      + '<feMerge><feMergeNode in="wgOuter"/></feMerge>'
      + '</filter>';

    // Clean outer-only luminous neon halo matching whichever accent_color is active
    svg += '<filter id="rBloom" x="-60%" y="-160%" width="220%" height="420%">'
      + '<feGaussianBlur in="SourceAlpha" stdDeviation="20" result="rOuter"/>'
      + '<feFlood flood-color="' + redCore + '" flood-opacity="0.82" result="rcOuter"/>'
      + '<feComposite in="rcOuter" in2="rOuter" operator="in" result="rgOuter"/>'
      + '<feMerge><feMergeNode in="rgOuter"/></feMerge>'
      + '</filter>';

    // Crisp micro-shadow on foreground letters for razor-sharp edge definition
    svg += '<filter id="crispEdge" x="-10%" y="-20%" width="120%" height="140%">'
      + '<feDropShadow dx="0" dy="2" stdDeviation="1.5" flood-color="#000000" flood-opacity="0.65"/>'
      + '</filter>';

    if (raw) {
      var mStart = momentStart(moment);
      var mEnd = momentEnd(moment);
      var beats = splitIntoBeats(raw, mStart, mEnd);
      var active = beats[0];
      for (var b = 0; b < beats.length; b++) {
        if (t >= beats[b].t0 && (t <= beats[b].t1 || b === beats.length - 1)) {
          active = beats[b];
          break;
        }
      }

      if (active && active.tokens.length) {
        var age = Math.max(0, t - active.t0);
        var beatDur = Math.max(0.18, active.t1 - active.t0);
        // Zero text blur: crisp micro-scale pop only
        var p = easeOutCubic(clamp01(age / 0.06));
        var scale = 0.96 + 0.04 * p;
        svg += '</defs>';

        var upperWords = [];
        for (var u = 0; u < active.tokens.length; u++) {
          upperWords.push(active.tokens[u].text.toUpperCase());
        }
        var fullStr = upperWords.join(' ');
        var mask = pickHighlightMask(active.tokens);
        var hasRed = false;
        var hasWhite = false;
        for (var m = 0; m < mask.length; m++) {
          if (mask[m]) hasRed = true; else hasWhite = true;
        }

        // Active karaoke word index proportional to character length across the beat
        var totalChars = 0;
        for (var c = 0; c < upperWords.length; c++) totalChars += Math.max(2, upperWords[c].length);
        var frac = clamp01(age / (beatDur * 0.88));
        var activeWordIdx = 0;
        var accChars = 0;
        for (var wi = 0; wi < upperWords.length; wi++) {
          if (frac >= accChars / Math.max(1, totalChars)) {
            activeWordIdx = wi;
          }
          accChars += Math.max(2, upperWords[wi].length);
        }

        // Big/small contrast: normal words 48px, highlighted power words 1.22x (~59px), auto-fit max width
        var effChars = 0;
        for (var ec = 0; ec < upperWords.length; ec++) {
          effChars += upperWords[ec].length * (mask[ec] ? 1.22 : 1.0) + (ec > 0 ? 0.6 : 0);
        }
        var baseSz = Math.round(63 * fScale);
        if (effChars > 18) {
          baseSz = Math.max(44, Math.round(baseSz * (18 / effChars)));
        }
        var bigSz = Math.round(baseSz * 1.22);

        var yPosKey = String(vars.y_pos || 'safe').toLowerCase();
        var yCenter = ({ safe: 1056, low: 1340, mid: 1140 })[yPosKey] || 1056;
        var textAttrs = 'x="540" y="' + yCenter + '" text-anchor="middle" xml:space="preserve" text-rendering="geometricPrecision" '
          + 'font-family="' + FONT + '" font-size="' + baseSz + '" font-weight="900" letter-spacing="-0.3"';

        svg += '<g transform="translate(540,' + yCenter + ') scale(' + scale.toFixed(4) + ') translate(-540,' + (-yCenter) + ')">';
        if (hasWhite) {
          svg += '<text ' + textAttrs + ' filter="url(#wBloom)">'
            + buildTspans(upperWords, mask, 'white_only', redCore, baseSz, bigSz, activeWordIdx) + '</text>';
        }
        if (hasRed) {
          svg += '<text ' + textAttrs + ' filter="url(#rBloom)">'
            + buildTspans(upperWords, mask, 'red_only', redCore, baseSz, bigSz, activeWordIdx) + '</text>';
        }
        svg += '<text ' + textAttrs + ' filter="url(#crispEdge)">'
          + buildTspans(upperWords, mask, 'core', redCore, baseSz, bigSz, activeWordIdx) + '</text>';
        svg += '</g>';

        var pBucket = p >= 0.99 ? 10 : Math.round(p * 10);
        capD = 'NG6:' + fullStr + '@' + pBucket + ':w' + activeWordIdx;
      } else {
        svg += '</defs>';
      }
    } else {
      svg += '</defs>';
    }

    K.renderSvg(root, svg);
    return capD;
  };

  window.occupiedRects = function () {
    var vars = state.vars || {};
    var yPosKey = String(vars.y_pos || 'safe').toLowerCase();
    var yCenter = ({ safe: 1056, low: 1340, mid: 1140 })[yPosKey] || 1056;
    return [{ slot: 'caption', x: 120, y: yCenter - 75, w: 840, h: 140 }];
  };
})();
