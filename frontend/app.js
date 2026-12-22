$(function () {
  const img = $('#img')[0], vid = $('#vid')[0], over = $('#over')[0], ctx = over.getContext('2d');
  const grab = document.createElement('canvas');
  let mode = 'image', stream = null, ws = null, url = null, video = null;
  let session = 0; // goes up on every mode change, so late replies are ignored

  const say = t => $('#msg').text(t);
  const fail = x => say((x.responseJSON && typeof x.responseJSON.detail === 'string') ? x.responseJSON.detail : 'Request failed. Check that the server is running.');
  const post = (path, data) => $.ajax({ url: path, type: 'POST', data, processData: false, contentType: false });

  function draw(faces, w, h) {
    over.width = w; over.height = h;
    const s = Math.max(2, w / 320);
    ctx.font = `600 ${s * 7}px Archivo, Arial`;
    faces.forEach(f => {
      const [x, y, bw, bh] = f.box, known = f.name !== 'Unknown';
      ctx.setLineDash(known ? [] : [s * 4, s * 3]);
      ctx.lineWidth = s * 2; ctx.strokeStyle = '#000'; ctx.strokeRect(x, y, bw, bh);
      ctx.lineWidth = s; ctx.strokeStyle = '#fff'; ctx.strokeRect(x, y, bw, bh);
      const label = known ? `${f.name} ${Math.round(f.confidence * 100)}%` : 'Unknown';
      const ly = Math.max(0, y - s * 10);
      ctx.fillStyle = '#fff'; ctx.fillRect(x, ly, ctx.measureText(label).width + s * 6, s * 10);
      ctx.fillStyle = '#000'; ctx.fillText(label, x + s * 3, ly + s * 7.5);
    });
  }
  function list(faces) {
    const ul = $('#faces').empty();
    if (!faces.length) return ul.append('<li class="empty">No faces in view</li>');
    faces.forEach(f => ul.append($('<li>').append($('<strong>').text(f.name),
      $('<span>').text(f.distance === null ? 'gallery empty' : 'distance ' + f.distance))));
  }
  const show = (faces, w, h) => { draw(faces, w, h); list(faces); };

  function reset() {
    session++;
    if (ws) { ws.close(); ws = null; }
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    vid.pause(); vid.srcObject = null; vid.removeAttribute('src'); vid.controls = false;
    video = null; $(img).add(vid).prop('hidden', true);
    show([], 0, 0); $('#lat,#fps').text('–');
    $('input[type=file]').val(''); $('#camStart,#enrolCam,#enrolFilesBtn').prop('disabled', false);
  }

  $('nav button').on('click', function () {
    reset(); mode = $(this).data('mode');
    $('nav button').removeClass('on'); $(this).addClass('on');
    $('[data-for]').each(function () { this.hidden = $(this).data('for') !== mode; });
    say({ image: 'Choose a photo to identify the faces in it.', video: 'Choose a short video.',
      webcam: 'Start the camera for live recognition.', enrol: 'Type a name, then add clear, front-facing photos.' }[mode]);
  });

  $('#imageFile').on('change', function () {
    const file = this.files[0]; if (!file) return;
    const id = ++session, data = new FormData(); data.append('file', file);
    URL.revokeObjectURL(url); url = URL.createObjectURL(file);
    img.src = url; img.hidden = false; show([], 0, 0); say('Looking for faces');
    post('/api/image', data).done(r => {
      if (id !== session) return;
      show(r.faces, r.width, r.height); $('#lat').text(r.latency_ms + ' ms');
      say(r.faces.length ? 'Done.' : 'No face found. Try a front-facing photo in good light.');
    }).fail(x => id === session && fail(x));
  });

  $('#videoFile').on('change', function () {
    const file = this.files[0]; if (!file) return;
    const id = ++session, data = new FormData(); data.append('file', file);
    video = null; show([], 0, 0);
    URL.revokeObjectURL(url); url = URL.createObjectURL(file);
    vid.src = url; vid.controls = true; vid.hidden = false; say('Processing the video. Please wait.');
    post('/api/video', data).done(r => {
      if (id !== session) return;
      video = r; $('#lat').text(r.latency_ms + ' ms'); $('#fps').text(r.processing_fps);
      say(`${r.frames} frames processed. Press play.`);
    }).fail(x => id === session && fail(x));
  });
  let shown = -1;
  (function tick() {
    if (mode === 'video' && video) {
      const i = Math.min(Math.floor(vid.currentTime * video.video_fps), video.results.length - 1);
      if (i !== shown || !over.width) { shown = i; show(video.results[i].faces, vid.videoWidth, vid.videoHeight); }
    }
    requestAnimationFrame(tick);
  })();

  async function camera() {
    const id = session;
    const s = await navigator.mediaDevices.getUserMedia({ video: true });
    if (id !== session) { s.getTracks().forEach(t => t.stop()); return false; }
    stream = s; vid.srcObject = s; vid.hidden = false; await vid.play();
    return true;
  }
  const frame = () => new Promise(done => {
    grab.width = 640; grab.height = Math.round(640 * vid.videoHeight / vid.videoWidth);
    grab.getContext('2d').drawImage(vid, 0, 0, grab.width, grab.height);
    grab.toBlob(done, 'image/jpeg', 0.8);
  });

  $('#camStart').on('click', async function () {
    $(this).prop('disabled', true);
    try { if (!await camera()) return; }
    catch (e) { $(this).prop('disabled', false); return say('Camera blocked. Allow camera access and try again.'); }
    const sock = ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/webcam`);
    const send = async () => { const b = await frame(); if (sock.readyState === 1) sock.send(b); };
    sock.onopen = () => { say('Live.'); send(); };
    sock.onmessage = e => {
      if (ws !== sock) return;
      const r = JSON.parse(e.data);
      show(r.faces, grab.width, grab.height); $('#fps').text(r.fps);
      if (r.latency_ms !== null) $('#lat').text(r.latency_ms + ' ms');
      send();
    };
    sock.onclose = () => { if (ws === sock) say('Connection lost. Stop the camera and start again.'); };
  });
  $('#camStop').on('click', () => { reset(); say('Camera stopped.'); });

  function enrol(blobs) {
    const data = new FormData();
    data.append('name', $('#name').val().trim());
    blobs.forEach((b, i) => data.append('files', b, b.name || `shot${i}.jpg`));
    say('Enrolling');
    return post('/api/enroll', data)
      .done(r => { say(`Enrolled ${r.name}: a face was found in ${r.images_used} of ${r.images_sent} photos.`); gallery(); })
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
      if (!stream && !await camera()) return;
      const shots = [];
      for (let i = 1; i <= 8; i++) {
        say(`Photo ${i} of 8. Look at the camera and turn your head slightly.`);
        await new Promise(r => setTimeout(r, 600));
        if (id !== session) return;
        shots.push(await frame());
      }
      enrol(shots).always(() => btns.prop('disabled', false));
    } catch (e) { btns.prop('disabled', false); say('Camera blocked. Allow camera access and try again.'); }
  });

  function gallery() {
    $.get('/api/gallery').done(people => {
      const ul = $('#gallery').empty();
      if (!people.length) ul.append('<li class="empty">No one enrolled yet</li>');
      people.forEach(p => ul.append($('<li>').append($('<span>').text(`${p.name} (${p.images} photos)`),
        $('<button>').text('Delete').on('click', () => {
          if (confirm(`Delete ${p.name}?`))
            $.ajax({ url: '/api/gallery/' + encodeURIComponent(p.name), type: 'DELETE' }).done(gallery).fail(fail);
        }))));
    }).fail(fail);
  }

  const labels = () => { $('#thOut').text($('#th').val()); $('#skipOut').text($('#skip').val()); };
  $('#th,#skip').on('input', labels).on('change', () => $.ajax({ url: '/api/settings', type: 'POST', contentType: 'application/json',
    data: JSON.stringify({ threshold: +$('#th').val(), skip: +$('#skip').val() }) }).fail(fail));

  $.get('/api/settings').done(s => { $('#th').val(s.threshold); $('#skip').val(s.skip); labels(); });
  $.get('/api/health').done(h => $('#health').text('Server online, ' + h.device)).fail(() => $('#health').text('Server offline'));
  gallery();
});
