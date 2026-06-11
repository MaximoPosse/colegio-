/* ============================================
   COLEGIO SAN GABRIEL - FACEID SYSTEM
   Face Recognition + Role-based Auth + Dashboard
   ============================================ */

// --- CONFIG ---
const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
const STORAGE_KEY = 'faceid_users';
const LOG_KEY = 'faceid_logs';
const SIMILARITY_THRESHOLD = 0.5;

// --- STATE ---
let isRegistering = false;
let modelsLoaded = false;
let faceMatcher = null;
let storedUsers = [];
let currentUser = null;
let isRecognizing = false;
let recognitionCooldown = false;
let detectionInterval = null;

// --- DOM REFS ---
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const faceStatus = document.getElementById('faceStatus');
const btnRegister = document.getElementById('btnRegister');
const btnLogin = document.getElementById('btnLogin');
const btnLogout = document.getElementById('btnLogout');
const userName = document.getElementById('userName');
const userRole = document.getElementById('userRole');
const authSection = document.getElementById('authSection');
const loginMessage = document.getElementById('loginMessage');
const switchText = document.getElementById('switchText');
const switchAuth = document.getElementById('switchAuth');
const loadingBar = document.getElementById('loadingBar');
const loadingProgress = document.querySelector('.loading-progress');

const loginScreen = document.getElementById('loginScreen');
const dashboardScreen = document.getElementById('dashboardScreen');

// Dashboard elements
const dashboardUser = document.getElementById('dashboardUser');
const dashboardRole = document.getElementById('dashboardRole');
const welcomeName = document.getElementById('welcomeName');
const welcomeMsg = document.getElementById('welcomeMsg');
const profileName = document.getElementById('profileName');
const profileRole = document.getElementById('profileRole');
const profileId = document.getElementById('profileId');
const profileDate = document.getElementById('profileDate');

// --- UTILITY ---
function loadUsers() {
  try {
    const data = localStorage.getItem(STORAGE_KEY);
    storedUsers = data ? JSON.parse(data) : [];
  } catch { storedUsers = []; }
}

function saveUsers() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(storedUsers));
}

function addLog(action, user) {
  try {
    const logs = JSON.parse(localStorage.getItem(LOG_KEY) || '[]');
    logs.unshift({ action, user, time: new Date().toISOString() });
    if (logs.length > 200) logs.length = 200;
    localStorage.setItem(LOG_KEY, JSON.stringify(logs));
  } catch {}
}

function showMessage(text, type) {
  loginMessage.textContent = text;
  loginMessage.className = `message show ${type}`;
}

function hideMessage() {
  loginMessage.className = 'message';
  loginMessage.textContent = '';
}

function setLoading(active, pct) {
  loadingBar.classList.toggle('active', active);
  if (active) loadingProgress.style.width = pct + '%';
}

function setFaceStatus(text, type) {
  faceStatus.textContent = text;
  faceStatus.className = 'face-status' + (type ? ' ' + type : '');
}

// --- INIT ---
loadUsers();

// --- CAMERA ---
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' }
    });
    video.srcObject = stream;
    return new Promise(resolve => {
      video.onloadedmetadata = () => { video.play(); resolve(true); };
    });
  } catch (err) {
    setFaceStatus('Error: no se pudo acceder a la cámara', 'error');
    showMessage('Permite el acceso a la cámara para usar FaceID', 'error');
    return false;
  }
}

// --- FACE-API MODELS ---
async function loadModels() {
  try {
    setFaceStatus('Cargando modelos de IA...', 'info');
    await faceapi.nets.ssdMobilenetv1.loadFromUrl(MODEL_URL);
    await faceapi.nets.faceLandmark68Net.loadFromUrl(MODEL_URL);
    await faceapi.nets.faceRecognitionNet.loadFromUrl(MODEL_URL);
    modelsLoaded = true;
    setFaceStatus('Modelos cargados ✅', 'success');
    setTimeout(() => setFaceStatus('Mira al frente para iniciar', 'info'), 1500);
    return true;
  } catch (err) {
    setFaceStatus('Error cargando modelos', 'error');
    showMessage('No se pudieron cargar los modelos de IA. Verifica tu conexión.', 'error');
    return false;
  }
}

// --- COMPUTE DESCRIPTOR ---
async function getDescriptor(input) {
  const det = await faceapi.detectSingleFace(input)
    .withFaceLandmarks()
    .withFaceDescriptor();
  if (!det) return null;
  return det.descriptor;
}

async function getFullDetection(input) {
  const det = await faceapi.detectSingleFace(input)
    .withFaceLandmarks()
    .withFaceDescriptor();
  return det;
}

// --- DETECTION LOOP (login screen) ---
async function detectionLoop() {
  if (!modelsLoaded || !video.srcObject || isRecognizing || recognitionCooldown) return;

  const det = await faceapi.detectSingleFace(video)
    .withFaceLandmarks()
    .withFaceDescriptor();

  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  if (!det) {
    setFaceStatus('No se detecta rostro', '');
    return;
  }

  // Draw box + landmarks
  const dims = { width: video.videoWidth, height: video.videoHeight };
  const resized = faceapi.resizeResults(det, dims);
  const box = resized.detection.box;

  ctx.strokeStyle = '#c9a84c';
  ctx.lineWidth = 3;
  ctx.strokeRect(box.x, box.y, box.width, box.height);

  // Landmarks
  ctx.fillStyle = 'rgba(201, 168, 76, 0.7)';
  resized.landmarks.positions.forEach(p => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2, 0, 2 * Math.PI);
    ctx.fill();
  });

  // Match against stored users
  if (!isRegistering && storedUsers.length > 0) {
    const matcher = new faceapi.FaceMatcher(
      storedUsers.map(u => new faceapi.LabeledFaceDescriptors(u.id, [new Float32Array(u.descriptor)])),
      SIMILARITY_THRESHOLD
    );
    const best = matcher.findBestMatch(det.descriptor);
    if (best.label !== 'unknown') {
      const found = storedUsers.find(u => u.id === best.label);
      if (found) {
        setFaceStatus(`${found.name} (${found.role}) - ${Math.round((1 - best.distance) * 100)}%`, 'success');
        return;
      }
    }
    setFaceStatus('Rostro no registrado', 'error');
  } else if (!isRegistering) {
    setFaceStatus('Esperando detección...', 'info');
  }
}

// --- REGISTER ---
async function handleRegister() {
  const name = userName.value.trim();
  const role = userRole.value;
  if (!name) { showMessage('Ingresa tu nombre completo', 'error'); return; }

  isRegistering = true;
  btnRegister.disabled = true;
  btnLogin.disabled = true;
  setLoading(true, 20);
  hideMessage();

  setFaceStatus('Capturando rostro...', 'info');

  // Capture multiple frames for better descriptor
  const descriptors = [];
  for (let i = 0; i < 5; i++) {
    const desc = await getDescriptor(video);
    if (desc) descriptors.push(desc);
    setLoading(true, 20 + i * 12);
    await new Promise(r => setTimeout(r, 300));
  }

  if (descriptors.length < 3) {
    showMessage('No se pudo detectar el rostro correctamente. Asegúrate de tener buena iluminación.', 'error');
    setFaceStatus('Error de captura', 'error');
    isRegistering = false;
    btnRegister.disabled = false;
    btnLogin.disabled = false;
    setLoading(false);
    return;
  }

  // Average descriptor
  const avgDescriptor = averageDescriptors(descriptors);
  const id = 'user_' + Date.now();

  storedUsers.push({
    id,
    name,
    role,
    descriptor: Array.from(avgDescriptor),
    registeredAt: new Date().toISOString()
  });
  saveUsers();

  addLog('REGISTRO', { name, role });

  showMessage(`✅ Registro exitoso como ${role}. Bienvenido, ${name}!`, 'success');
  setFaceStatus('Registrado ✅', 'success');

  setLoading(true, 100);
  await new Promise(r => setTimeout(r, 600));
  setLoading(false);

  // Auto-login
  currentUser = storedUsers.find(u => u.id === id);
  enterDashboard();

  isRegistering = false;
  btnRegister.disabled = false;
  btnLogin.disabled = false;
}

function averageDescriptors(arr) {
  const len = arr[0].length;
  const avg = new Float32Array(len);
  for (const d of arr) {
    for (let i = 0; i < len; i++) avg[i] += d[i] / arr.length;
  }
  return avg;
}

// --- LOGIN ---
async function handleLogin() {
  if (storedUsers.length === 0) {
    showMessage('No hay usuarios registrados. Regístrate primero.', 'error');
    return;
  }

  isRecognizing = true;
  btnLogin.disabled = true;
  btnRegister.disabled = true;
  setLoading(true, 10);
  hideMessage();
  setFaceStatus('Reconociendo rostro...', 'info');

  // Capture descriptor
  const desc = await getDescriptor(video);
  if (!desc) {
    showMessage('No se pudo detectar un rostro. Intenta de nuevo.', 'error');
    setFaceStatus('Sin rostro detectado', 'error');
    isRecognizing = false;
    btnLogin.disabled = false;
    btnRegister.disabled = false;
    setLoading(false);
    return;
  }

  setLoading(true, 50);

  // Match
  const matcher = new faceapi.FaceMatcher(
    storedUsers.map(u => new faceapi.LabeledFaceDescriptors(u.id, [new Float32Array(u.descriptor)])),
    SIMILARITY_THRESHOLD
  );
  const best = matcher.findBestMatch(desc);
  setLoading(true, 80);

  if (best.label === 'unknown') {
    showMessage('Rostro no reconocido. ¿Estás registrado?', 'error');
    setFaceStatus('No reconocido', 'error');
    addLog('INTENTO FALLIDO', { name: 'Desconocido' });
    isRecognizing = false;
    btnLogin.disabled = false;
    btnRegister.disabled = false;
    setLoading(false);
    return;
  }

  const found = storedUsers.find(u => u.id === best.label);
  if (!found) {
    showMessage('Error al recuperar usuario', 'error');
    isRecognizing = false;
    btnLogin.disabled = false;
    btnRegister.disabled = false;
    setLoading(false);
    return;
  }

  const confidence = Math.round((1 - best.distance) * 100);
  currentUser = found;
  addLog('LOGIN', { name: found.name, role: found.role, confidence });

  showMessage(`✅ Bienvenido ${found.name} - ${found.role} (${confidence}% coincidencia)`, 'success');
  setFaceStatus(`Reconocido ✅ ${confidence}%`, 'success');

  setLoading(true, 100);
  await new Promise(r => setTimeout(r, 500));
  setLoading(false);

  enterDashboard();
  isRecognizing = false;
  btnLogin.disabled = false;
  btnRegister.disabled = false;
}

// --- DASHBOARD ---
function enterDashboard() {
  if (!currentUser) return;

  loginScreen.classList.remove('active');
  dashboardScreen.classList.add('active');

  // Populate dashboard
  dashboardUser.textContent = currentUser.name;
  dashboardRole.textContent = currentUser.role;
  welcomeName.textContent = currentUser.name;

  const roleGreetings = {
    'DOCENTE': 'Revisa tus horarios y alumnado.',
    'ALUMNO': 'Revisa tus notas y asistencia.',
    'DIRECTIVO': 'Panel de administración institucional.',
    'JEFE DE AREA': 'Gestión de áreas y docentes.',
    'AUXILIAR': 'Control de asistencia y tareas.'
  };
  welcomeMsg.textContent = roleGreetings[currentUser.role] || 'Has iniciado sesión correctamente.';
  profileName.textContent = currentUser.name;
  profileRole.textContent = currentUser.role;
  profileId.textContent = currentUser.id;
  profileDate.textContent = new Date(currentUser.registeredAt).toLocaleDateString('es-AR', {
    year: 'numeric', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit'
  });

  // Show/hide admin section based on role
  const adminNav = document.querySelector('.nav-item[data-section="admin"]');
  const allowed = ['DIRECTIVO', 'JEFE DE AREA'];
  adminNav.style.display = allowed.includes(currentUser.role) ? 'block' : 'none';

  // Update admin user count
  document.getElementById('adminUserCount').textContent = storedUsers.length;

  stopCamera();
}

function leaveDashboard() {
  if (currentUser) {
    addLog('LOGOUT', { name: currentUser.name, role: currentUser.role });
    currentUser = null;
  }
  dashboardScreen.classList.remove('active');
  loginScreen.classList.add('active');
  userName.value = '';
  hideMessage();
  setFaceStatus('Cámara reiniciada', 'info');
  startCameraForLogin();
}

// --- CAMERA CONTROL ---
function stopCamera() {
  if (video.srcObject) {
    video.srcObject.getTracks().forEach(t => t.stop());
    video.srcObject = null;
  }
  if (detectionInterval) {
    clearInterval(detectionInterval);
    detectionInterval = null;
  }
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

async function startCameraForLogin() {
  const ok = await startCamera();
  if (ok) {
    setTimeout(() => {
      if (video.videoWidth > 0) {
        overlay.width = video.videoWidth;
        overlay.height = video.videoHeight;
      }
    }, 500);

    if (detectionInterval) clearInterval(detectionInterval);
    detectionInterval = setInterval(detectionLoop, 400);
  }
}

// --- NAVIGATION (Dashboard tabs) ---
document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', () => {
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
    item.classList.add('active');
    document.querySelectorAll('.dash-section').forEach(s => s.classList.remove('active'));
    const section = document.getElementById('section-' + item.dataset.section);
    if (section) section.classList.add('active');
  });
});

// --- ADMIN BUTTONS ---
document.getElementById('btnListUsers').addEventListener('click', () => {
  const out = document.getElementById('adminOutput');
  out.classList.add('show');
  if (storedUsers.length === 0) {
    out.innerHTML = '<p>No hay usuarios registrados.</p>';
    return;
  }
  let html = '<ul>';
  storedUsers.forEach(u => {
    html += `<li><strong>${u.name}</strong> - ${u.role} <small>(${new Date(u.registeredAt).toLocaleDateString()})</small></li>`;
  });
  html += '</ul>';
  out.innerHTML = html;
});

document.getElementById('btnClearData').addEventListener('click', () => {
  if (confirm('¿Eliminar TODOS los datos faciales registrados?')) {
    storedUsers = [];
    saveUsers();
    document.getElementById('adminUserCount').textContent = 0;
    document.getElementById('adminOutput').classList.add('show');
    document.getElementById('adminOutput').innerHTML = '<p>✅ Todos los datos han sido eliminados.</p>';
  }
});

document.getElementById('btnViewLogs').addEventListener('click', () => {
  const out = document.getElementById('adminOutput');
  out.classList.add('show');
  try {
    const logs = JSON.parse(localStorage.getItem(LOG_KEY) || '[]');
    if (logs.length === 0) {
      out.innerHTML = '<p>No hay registros de actividad.</p>';
      return;
    }
    let html = '<ul>';
    logs.slice(0, 30).forEach(log => {
      const time = new Date(log.time).toLocaleString('es-AR');
      html += `<li><small>${time}</small> <strong>${log.action}</strong> - ${log.user.name} (${log.user.role || log.user.confidence ? log.user.confidence + '%' : ''})</li>`;
    });
    html += '</ul>';
    out.innerHTML = html;
  } catch {
    out.innerHTML = '<p>Error al leer logs.</p>';
  }
});

// --- SWITCH AUTH MODE ---
let isLoginMode = false;

switchAuth.addEventListener('click', (e) => {
  e.preventDefault();
  isLoginMode = !isLoginMode;
  if (isLoginMode) {
    switchText.innerHTML = '¿Nuevo usuario? <a href="#" id="switchAuth">Regístrate</a>';
    document.querySelector('.btn-group').style.display = 'none';
    btnLogin.style.display = 'inline-flex';
    btnLogin.style.flex = '1';
    document.querySelector('.btn-group').style.display = 'flex';
    btnRegister.style.display = 'none';
    btnLogin.style.display = 'flex';
    btnLogin.focus();
    hideMessage();
    setFaceStatus('Modo login - Mira a la cámara', 'info');
  } else {
    switchText.innerHTML = '¿Ya tienes cuenta? <a href="#" id="switchAuth">Inicia sesión</a>';
    btnRegister.style.display = 'flex';
    btnLogin.style.display = 'none';
    document.querySelector('.btn-group').style.display = 'flex';
    hideMessage();
    setFaceStatus('Modo registro - Completa tus datos', 'info');
  }
  // Re-bind click on the newly created link
  document.getElementById('switchAuth').addEventListener('click', switchAuth.click.bind(switchAuth));
});

// --- EVENT BINDINGS ---
btnRegister.addEventListener('click', handleRegister);
btnLogin.addEventListener('click', handleLogin);
btnLogout.addEventListener('click', leaveDashboard);

// Enable buttons when face is detected
// (buttons are enabled once models load)

// --- BOOT ---
async function init() {
  btnRegister.disabled = true;
  btnLogin.disabled = true;
  btnLogin.style.display = 'none'; // default to register mode
  btnRegister.style.display = 'flex';

  await startCameraForLogin();
  const modelsOk = await loadModels();

  if (modelsOk) {
    btnRegister.disabled = false;
    btnLogin.disabled = false;
    setFaceStatus('Sistema listo ✅ - Completa tus datos', 'info');
  } else {
    setFaceStatus('Error de inicialización', 'error');
  }
}

init();

// Handle video resize
video.addEventListener('resize', () => {
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
});

console.log('🏫 Colegio San Gabriel - FaceID System loaded');
console.log('📸 Usuarios registrados:', storedUsers.length);
