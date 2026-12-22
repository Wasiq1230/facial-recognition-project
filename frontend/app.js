$(function () {
  const img = $('#img')[0], vid = $('#vid')[0], over = $('#over')[0], ctx = over.getContext('2d');
  const stage = $('#stage')[0], grab = document.createElement('canvas');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let mode = 'image', stream = null, ws = null, url = null, video = null;
  let session = 0; // incremented on every mode/input change so late replies are ignored
  let targetFaces = [], displayBoxes = [], mediaW = 0, mediaH = 0, lastListKey = '', shown = -1;

  const say = t => $('#msg').text(t);
  const fail = x => {
    setScanning(false);
    say((x && x.responseJSON && typeof x.responseJSON.detail === 'string')
      ? x.responseJSON.detail
      : 'Request failed. Check that the server is running.');
  };
  const post = (path, data) => $.ajax({ url: path, type: 'POST', data, processData: false, contentType: false });
  const setScanning = on => stage.classList.toggle('is-scanning', Boolean(on));
  const setHasMedia = on => stage.classList.toggle('has-media', Boolean(on));

  // Sliding active-tab indicator (layoutId-style spring motion)
  const indicator = document.querySelector('.tab-indicator');
  function moveIndicator(btn) {
    if (!btn || !indicator) return;
    indicator.style.width = btn.offsetWidth + 'px';
    indicator.style.transform = `translateX(${btn.offsetLeft}px)`;
  }

  // Dynamic black progress fill for monochrome sliders
  function syncRange(el) {
    const min = parseFloat(el.min), max = parseFloat(el.max), val = parseFloat(el.value);
    const pct = ((val - min) / (max - min)) * 100;
    el.style.setProperty('--fill', `${Math.max(0, Math.min(100, pct))}%`);
  }

  // Draw crisp After-Effects-style corner-bracket tracking reticles
  function draw(faces, w, h, boxesOverride) {
    if (!w || !h) {
      over.width = 0; over.height = 0;
      return;
    }
    if (over.width !== w || over.height !== h) {
      over.width = w; over.height = h;
    } else {
      ctx.clearRect(0, 0, w, h);
    }

    const s = Math.max(1.5, Math.min(4, w / 340));
    const fontSize = Math.round(s * 6.8);
    ctx.font = `600 ${fontSize}px Inter, Arial, sans-serif`;

    faces.forEach((f, idx) => {
      const box = boxesOverride && boxesOverride[idx] ? boxesOverride[idx] : f.box;
      const [x, y, bw, bh] = box;
      const known = f.name !== 'Unknown';
      const cl = Math.max(10, Math.min(bw, bh) * 0.22);

      // Subtle outer tracking frame
      ctx.save();
      ctx.lineWidth = Math.max(1, s * 0.55);
      ctx.strokeStyle = known ? 'rgba(255,255,255,0.34)' : 'rgba(255,255,255,0.55)';
      ctx.setLineDash(known ? [] : [s * 3.5, s * 2.5]);
      ctx.strokeRect(x, y, bw, bh);
      ctx.restore();

      // Sharp L-shaped corner brackets with dark halo for contrast on any background
      const drawCorners = (color, lw) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.lineCap = 'square';
        ctx.setLineDash([]);
        ctx.beginPath();
        // top-left
        ctx.moveTo(x, y + cl); ctx.lineTo(x, y); ctx.lineTo(x + cl, y);
        // top-right
        ctx.moveTo(x + bw - cl, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + cl);
        // bottom-right
        ctx.moveTo(x + bw, y + bh - cl); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw - cl, y + bh);
        // bottom-left
        ctx.moveTo(x + cl, y + bh); ctx.lineTo(x, y + bh); ctx.lineTo(x, y + bh - cl);
        ctx.stroke();
      };
      drawCorners('rgba(0,0,0,0.65)', s * 2.1);
      drawCorners('#FFFFFF', s * 1.05);

      // Clean monochrome label tag
      const label = known ? `${f.name}  ${Math.round(f.confidence * 100)}%` : 'Unknown';
      const padX = s * 3.5, tagH = fontSize + s * 4.5;
      const tagW = ctx.measureText(label).width + padX * 2;
      const lx = Math.max(2, Math.min(w - tagW - 2, x));
      const ly = y - tagH - s * 1.5 >= 0 ? y - tagH - s * 1.5 : y + s * 2;

      ctx.fillStyle = known ? '#FFFFFF' : '#09090B';
      ctx.fillRect(lx, ly, tagW, tagH);
      if (!known) {
        ctx.strokeStyle = 'rgba(255,255,255,0.85)';
        ctx.lineWidth = Math.max(1, s * 0.5);
        ctx.strokeRect(lx, ly, tagW, tagH);
      }
      ctx.fillStyle = known ? '#09090B' : '#FFFFFF';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, lx + padX, ly + tagH / 2 + 0.5);
    });
  }

  function renderList(faces) {
    const key = faces.map(f => `${f.name}|${f.distance}|${f.confidence}`).join(';');
    if (key === lastListKey) return;
    lastListKey = key;

    const ul = $('#faces');
    if (!faces.length) {
      ul.html('<li class="empty">No faces in view</li>');
      return;
    }

    const existing = ul.children('.face-item');
    if (existing.length === faces.length) {
      faces.forEach((f, i) => {
        const li = existing.eq(i);
        li.find('strong').text(f.name);
        li.find('.face-dist').text(f.distance === null ? 'empty gallery' : f.distance.toFixed(3));
        li.find('.face-bar > i').css('width', `${Math.round((f.confidence || 0) * 100)}%`);
      });
      return;
    }

    ul.empty();
    faces.forEach(f => {
      const pct = Math.round((f.confidence || 0) * 100);
      ul.append(
        $('<li class="face-item">').append(
          $('<div class="face-row">').append(
            $('<strong>').text(f.name),
            $('<span class="face-dist">').text(f.distance === null ? 'empty gallery' : f.distance.toFixed(3))
          ),
          $('<div class="face-bar">').append($('<i>').css('width', pct + '%'))
        )
      );
    });
  }

  function show(faces, w, h, smooth) {
    mediaW = w; mediaH = h;
    targetFaces = faces;
    if (!smooth || reducedMotion || displayBoxes.length !== faces.length) {
      displayBoxes = faces.map(f => f.box.slice());
      draw(faces, w, h, displayBoxes);
    }
    renderList(faces);
  }

  // Smooth 60fps animation loop (video sync + spring lerp for live webcam boxes)
  (function tick() {
    if (mode === 'video' && video && video.results.length && vid.videoWidth) {
      const i = Math.min(Math.max(0, Math.floor(vid.currentTime * video.video_fps)), video.results.length - 1);
      if (i !== shown || !over.width) {
        shown = i;
        show(video.results[i].faces, vid.videoWidth, vid.videoHeight, false);
      }
    } else if (mode === 'webcam' && mediaW && mediaH && targetFaces.length && displayBoxes.length === targetFaces.length && !reducedMotion) {
      let moved = false;
      for (let i = 0; i < targetFaces.length; i++) {
        const t = targetFaces[i].box, d = displayBoxes[i];
        for (let k = 0; k < 4; k++) {
          const diff = t[k] - d[k];
          if (Math.abs(diff) > 0.25) {
            d[k] += diff * 0.28;
            moved = true;
          } else {
            d[k] = t[k];
          }
        }
      }
      if (moved) draw(targetFaces, mediaW, mediaH, displayBoxes);
    }
    requestAnimationFrame(tick);
  })();

  function reset() {
    session++;
    if (ws) { ws.close(); ws = null; }
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    vid.pause(); vid.srcObject = null; vid.removeAttribute('src'); vid.controls = false;
    video = null; shown = -1; lastListKey = '';
    $(img).add(vid).prop('hidden', true);
    setHasMedia(false); setScanning(false);
    targetFaces = []; displayBoxes = []; mediaW = 0; mediaH = 0;
    draw([], 0, 0); renderList([]);
    $('#lat,#fps').text('–');
    $('input[type=file]').val('');
    $('#camStart,#enrolCam,#enrolFilesBtn').prop('disabled', false);
  }

  // Mode switching with sliding indicator + panel fade
  $('.tab-btn').on('click', function () {
    if (this.dataset.mode === mode) return;
    reset();
    mode = this.dataset.mode;
    $('.tab-btn').removeClass('on').attr('aria-selected', 'false');
    $(this).addClass('on').attr('aria-selected', 'true');
    moveIndicator(this);

    $('[data-for]').each(function () {
      const match = this.dataset.for === mode;
      this.hidden = !match;
      if (match) {
        this.classList.remove('panel-enter');
        void this.offsetWidth;
        this.classList.add('panel-enter');
      }
    });

    say({
      image: 'Choose a photo to identify the faces in it.',
      video: 'Choose a short video file.',
      webcam: 'Start the camera for live recognition.',
      enrol: 'Type a name, then upload clear front-facing photos or capture 8 shots.'
    }[mode]);
  });

  // Image mode
  $('#imageFile').on('change', function () {
    const file = this.files[0]; if (!file) return;
    const id = ++session, data = new FormData(); data.append('file', file);
    URL.revokeObjectURL(url); url = URL.createObjectURL(file);
    img.src = url; img.hidden = false; setHasMedia(true); setScanning(true);
    show([], 0, 0, false); say('Scanning image...');
    post('/api/image', data).done(r => {
      if (id !== session) return;
      setScanning(false);
      show(r.faces, r.width, r.height, false);
      $('#lat').text(r.latency_ms + ' ms');
      say(r.faces.length ? `Done. Found ${r.faces.length} face${r.faces.length > 1 ? 's' : ''}.`
        : 'No face found. Try a front-facing photo in good light.');
    }).fail(x => id === session && fail(x));
  });

  // Video mode
  $('#videoFile').on('change', function () {
    const file = this.files[0]; if (!file) return;
    const id = ++session, data = new FormData(); data.append('file', file);
    video = null; shown = -1; show([], 0, 0, false);
    URL.revokeObjectURL(url); url = URL.createObjectURL(file);
    vid.src = url; vid.controls = true; vid.hidden = false; setHasMedia(true); setScanning(true);
    say('Processing video...');
    post('/api/video', data).done(r => {
      if (id !== session) return;
      setScanning(false);
      video = r; $('#lat').text(r.latency_ms + ' ms'); $('#fps').text(r.processing_fps);
      say(`${r.frames} frames processed. Press play.`);
    }).fail(x => id === session && fail(x));
  });

  // Webcam helpers
  async function camera() {
    const id = session;
    const s = await navigator.mediaDevices.getUserMedia({ video: true });
    if (id !== session) { s.getTracks().forEach(t => t.stop()); return false; }
    stream = s; vid.srcObject = s; vid.hidden = false; setHasMedia(true);
    await vid.play();
    return true;
  }

  const frame = () => new Promise(done => {
    if (!vid.videoWidth || !vid.videoHeight) return done(null);
    grab.width = 640;
    grab.height = Math.round(640 * vid.videoHeight / vid.videoWidth);
    grab.getContext('2d').drawImage(vid, 0, 0, grab.width, grab.height);
    grab.toBlob(done, 'image/jpeg', 0.8);
  });

  $('#camStart').on('click', async function () {
    $(this).prop('disabled', true);
    try { if (!await camera()) return; }
    catch (e) { $(this).prop('disabled', false); return say('Camera blocked. Allow camera access and try again.'); }

    setScanning(true);
    const sock = ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/webcam`);
    const send = async () => {
      if (ws !== sock || sock.readyState !== 1) return;
      const b = await frame();
      if (!b) return setTimeout(send, 80);
      if (sock.readyState === 1) sock.send(b);
    };
    sock.onopen = () => { say('Live.'); send(); };
    sock.onmessage = e => {
      if (ws !== sock) return;
      const r = JSON.parse(e.data);
      show(r.faces, grab.width, grab.height, true);
      $('#fps').text(r.fps);
      if (r.latency_ms !== null) $('#lat').text(r.latency_ms + ' ms');
      send();
    };
    sock.onerror = () => { if (ws === sock) { setScanning(false); say('WebSocket error. Check that the server is running.'); } };
    sock.onclose = () => { if (ws === sock) { setScanning(false); say('Connection lost. Press Stop and start again.'); } };
  });

  $('#camStop').on('click', () => { reset(); say('Camera stopped.'); });

  // Enrolment
  function enrol(blobs) {
    const data = new FormData();
    data.append('name', $('#name').val().trim());
    blobs.forEach((b, i) => data.append('files', b, b.name || `shot${i}.jpg`));
    setScanning(true); say('Enrolling...');
    return post('/api/enroll', data)
      .done(r => {
        setScanning(false);
        say(`Enrolled ${r.name}: face found in ${r.images_used} of ${r.images_sent} photos.`);
        gallery();
      })
      .fail(fail);
  }

  $('#enrolFilesBtn').on('click', () => {
    const files = [...$('#enrolFiles')[0].files];
    if (!$('#name').val().trim() || !files.length) return say('Type a name and choose at least one photo.');
    enrol(files);
  });

  $('#enrolCam').on('click', async function () {
    if (!$('#name').val().trim()) return say('Type a name first.');
    const btns = $('#enrolCam,#enrolFilesBtn').prop('disabled', true), id = session;
    try {
      if (!stream && !await camera()) { btns.prop('disabled', false); return; }
      setScanning(true);
      const shots = [];
      for (let i = 1; i <= 8; i++) {
        say(`Capturing ${i} of 8. Look at the camera and turn slightly.`);
        await new Promise(r => setTimeout(r, 600));
        if (id !== session) return;
        let b = await frame();
        for (let tries = 0; !b && tries < 5 && id === session; tries++) {
          await new Promise(r => setTimeout(r, 100));
          b = await frame();
        }
        if (b) shots.push(b);
      }
      if (!shots.length) { setScanning(false); btns.prop('disabled', false); return say('Camera was not ready. Try again.'); }
      enrol(shots).always(() => btns.prop('disabled', false));
    } catch (e) {
      setScanning(false);
      btns.prop('disabled', false);
      say('Camera blocked. Allow camera access and try again.');
    }
  });

  function gallery() {
    $.get('/api/gallery').done(people => {
      $('#galCount').text(people.length);
      const ul = $('#gallery').empty();
      if (!people.length) return ul.append('<li class="empty">No one enrolled yet</li>');
      people.forEach(p => {
        ul.append(
          $('<li class="gallery-item">').append(
            $('<div>').append($('<span>').text(p.name), $('<span class="gallery-meta">').text(`${p.images} img`)),
            $('<button type="button" class="del-btn">').text('Delete').on('click', () => {
              if (confirm(`Delete ${p.name}?`)) {
                $.ajax({ url: '/api/gallery/' + encodeURIComponent(p.name), type: 'DELETE' }).done(gallery).fail(fail);
              }
            })
          )
        );
      });
    }).fail(fail);
  }

  // Settings sliders
  const labels = () => {
    $('#thOut').text(Number($('#th').val()).toFixed(2));
    $('#skipOut').text($('#skip').val() + 'x');
    syncRange($('#th')[0]);
    syncRange($('#skip')[0]);
  };
  $('#th,#skip').on('input', labels).on('change', () => {
    $.ajax({
      url: '/api/settings',
      type: 'POST',
      contentType: 'application/json',
      data: JSON.stringify({ threshold: +$('#th').val(), skip: +$('#skip').val() })
    }).fail(fail);
  });

  // Initial load
  moveIndicator(document.querySelector('.tab-btn.on'));
  window.addEventListener('resize', () => moveIndicator(document.querySelector('.tab-btn.on')));
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => moveIndicator(document.querySelector('.tab-btn.on')));
  }

  $.get('/api/settings').done(s => {
    $('#th').val(s.threshold);
    $('#skip').val(s.skip);
    labels();
  });

  $.get('/api/health').done(h => {
    $('#healthWrap').removeClass('offline').addClass('online');
    $('#health').text(`online · ${h.device}`);
  }).fail(() => {
    $('#healthWrap').removeClass('online').addClass('offline');
    $('#health').text('offline');
  });

  gallery();
});