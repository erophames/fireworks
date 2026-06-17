/* Nightbloom — a hyper-real fireworks nocturne.
 * WebGL2, no dependencies. HDR pipeline: persistence trails → bloom chain →
 * composite (sky / skyline / smoke) → water reflection + ACES tonemap.
 * Synthesized audio via WebAudio. */
'use strict';
(function () {

const TAU = Math.PI * 2;
const R = Math.random;
const rr = (a, b) => a + R() * (b - a);
const ri = (a, b) => Math.floor(rr(a, b + 1));
const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const lerp = (a, b, t) => a + (b - a) * t;
const pick = (arr) => arr[(R() * arr.length) | 0];

// ---------------------------------------------------------------- DOM / GL
const canvas = document.getElementById('view');
const introEl = document.getElementById('intro');
const soundBtn = document.getElementById('sound');

const gl = canvas.getContext('webgl2', {
  alpha: false, antialias: false, depth: false, stencil: false,
  premultipliedAlpha: true, powerPreference: 'high-performance'
});
if (!gl) { document.getElementById('nogl').style.display = 'flex'; return; }

const hasFloat = !!gl.getExtension('EXT_color_buffer_float');
const MAX_POINT = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1] || 256;
// In the rare LDR fallback everything is scaled down so colors survive 8-bit.
const HDR = hasFloat ? 1.0 : 0.32;

// ---------------------------------------------------------------- constants
const FOV = 1150;          // perspective focal length, px
const G = 430;             // gravity, world px / s^2
const HORIZON = 0.80;      // fraction of viewport height, from the top
const PN = 65536;          // particle pool
const SMOKE_MAX = 600;
const FLASH_MAX = 8;
const BLOOM_LEVELS = 6;

let cssW = 2, cssH = 2, devW = 2, devH = 2;
let horizonPx = 1;
let dprQ = Math.min(window.devicePixelRatio || 1, 1.75);
let qualityScale = 1;      // auto-tuned
let wind = 12;
const CALM = matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------------------------------------------------------------- shaders
function compile(type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS))
    throw new Error('shader: ' + gl.getShaderInfoLog(sh) + '\n' + src);
  return sh;
}
function program(vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS))
    throw new Error('link: ' + gl.getProgramInfoLog(p));
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) u[gl.getActiveUniform(p, i).name] = gl.getUniformLocation(p, gl.getActiveUniform(p, i).name);
  return { p, u };
}

const QUAD_VS = `#version 300 es
out vec2 vUv;
void main(){
  vec2 p = vec2(float((gl_VertexID<<1)&2), float(gl_VertexID&2));
  vUv = p;
  gl_Position = vec4(p*2.0-1.0, 0.0, 1.0);
}`;

const NOISE_GLSL = `
float hash21(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float vnoise(vec2 p){
  vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);
  float a=hash21(i), b=hash21(i+vec2(1.,0.)), c=hash21(i+vec2(0.,1.)), d=hash21(i+vec2(1.,1.));
  return mix(mix(a,b,f.x), mix(c,d,f.x), f.y);
}
float fbm(vec2 p){
  float v=0.0, a=0.5;
  for(int i=0;i<3;i++){ v+=a*vnoise(p); p*=2.03; a*=0.5; }
  return v;
}`;

const DECAY_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex;
uniform float uDecay, uSub;
void main(){
  vec3 c = texture(uTex, vUv).rgb;
  o = vec4(max(c*uDecay - uSub, 0.0), 1.0);
}`;

const POINT_VS = `#version 300 es
layout(location=0) in vec2 aPos;
layout(location=1) in vec3 aCol;
layout(location=2) in float aSize;
out vec3 vCol;
void main(){
  vCol = aCol;
  gl_Position = vec4(aPos, 0.0, 1.0);
  gl_PointSize = aSize;
}`;

const POINT_FS = `#version 300 es
precision highp float;
in vec3 vCol; out vec4 o;
void main(){
  vec2 d = gl_PointCoord*2.0 - 1.0;
  float r2 = dot(d,d);
  if (r2 > 1.0) discard;
  float i = exp(-4.5*r2) + 0.32*exp(-1.8*r2);
  o = vec4(vCol*i, 1.0);
}`;

const BRIGHT_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uThresh, uKnee;
void main(){
  vec3 c = 0.25*( texture(uTex, vUv+uTexel*vec2(-1.,-1.)).rgb
                + texture(uTex, vUv+uTexel*vec2( 1.,-1.)).rgb
                + texture(uTex, vUv+uTexel*vec2(-1., 1.)).rgb
                + texture(uTex, vUv+uTexel*vec2( 1., 1.)).rgb );
  float br = max(c.r, max(c.g, c.b));
  float soft = clamp(br - uThresh + uKnee, 0.0, 2.0*uKnee);
  soft = soft*soft/(4.0*uKnee + 1e-4);
  float w = max(soft, br - uThresh) / max(br, 1e-4);
  o = vec4(c*max(w, 0.0), 1.0);
}`;

const DOWN_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex;
uniform vec2 uTexel;
void main(){
  vec3 c = 0.25*( texture(uTex, vUv+uTexel*vec2(-1.,-1.)).rgb
                + texture(uTex, vUv+uTexel*vec2( 1.,-1.)).rgb
                + texture(uTex, vUv+uTexel*vec2(-1., 1.)).rgb
                + texture(uTex, vUv+uTexel*vec2( 1., 1.)).rgb );
  o = vec4(c, 1.0);
}`;

const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex;
uniform vec2 uDir;
void main(){
  vec3 c = texture(uTex, vUv).rgb*0.2270;
  c += (texture(uTex, vUv+uDir*1.3846).rgb + texture(uTex, vUv-uDir*1.3846).rgb)*0.3162;
  c += (texture(uTex, vUv+uDir*3.2308).rgb + texture(uTex, vUv-uDir*3.2308).rgb)*0.0703;
  o = vec4(c, 1.0);
}`;

const COMP_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uSky;
uniform float uTime, uHorizon, uAspect, uHdr;
uniform vec2 uRes;
uniform vec4 uFlash[${FLASH_MAX}];
uniform vec3 uFlashCol[${FLASH_MAX}];
${NOISE_GLSL}
float fbm5(vec2 p){
  float v=0.0, am=0.5;
  for(int i=0;i<5;i++){ v+=am*vnoise(p); p*=2.13; am*=0.5; }
  return v;
}
void main(){
  float a = clamp((vUv.y - uHorizon) / (1.0 - uHorizon), 0.0, 1.0);
  // night sky gradient + city glow band + low haze
  vec3 col = mix(vec3(0.042,0.054,0.085), vec3(0.0045,0.0056,0.0125), pow(a, 0.62));
  col += vec3(0.105,0.058,0.024)*exp(-a*7.5);
  col += vec3(0.010,0.014,0.028)*exp(-a*2.2);
  // stars: round soft points, few bright + many faint, slow twinkle
  vec2 sg = vUv*uRes/8.0;
  vec2 cell = floor(sg);
  float h = hash21(cell);
  if (h > 0.82) {
    vec2 pos = cell + 0.15 + 0.7*vec2(fract(h*73.137), fract(h*191.73));
    float d = length(sg - pos)*8.0;
    float mag = pow((h - 0.82)/0.18, 5.0);
    float tw = 0.55 + 0.45*sin(uTime*(0.8 + 3.0*fract(h*51.0)) + h*70.0);
    col += vec3(0.70,0.78,1.0)*exp(-d*d*0.55)*mag*tw*0.9*smoothstep(0.10, 0.5, a);
  }
  // moon
  vec2 md = (vUv - vec2(0.78, 0.84))*vec2(uAspect, 1.0);
  float mr = length(md);
  float disc = smoothstep(0.0235, 0.0215, mr);
  float surf = fbm(md*240.0 + 5.0);
  col = mix(col, vec3(0.86,0.82,0.70)*(0.70 + 0.30*surf), disc*0.92);
  col += vec3(0.45,0.43,0.36)*exp(-mr*26.0)*0.085;
  // cloud deck: domain-warped fbm drifting on the wind
  vec2 cp = vec2(vUv.x*uAspect, vUv.y);
  vec2 drift = vec2(uTime*0.0045, uTime*0.0006);
  float warp = fbm((cp + drift)*3.1);
  float cn = fbm5((cp + drift*1.7)*2.3 + (warp - 0.5)*2.6 + vec2(7.3, 2.1));
  float dens = clamp((cn - 0.52)*3.4, 0.0, 1.0)*smoothstep(0.05, 0.30, a);
  // unlit night cloud: faint moon silver + city amber from below
  vec3 cloudCol = vec3(0.028,0.034,0.050)
                + vec3(0.55,0.53,0.46)*exp(-mr*7.0)*0.085
                + vec3(0.10,0.055,0.022)*exp(-a*5.0)*0.55;
  // burst flashes: light the haze, and pool on the cloud bases above
  vec3 cloudGlow = vec3(0.0);
  vec3 hazeGlow = vec3(0.0);
  for (int i = 0; i < ${FLASH_MAX}; i++) {
    float fi = uFlash[i].z;
    if (fi <= 0.001) continue;
    vec2 fd = (vUv - uFlash[i].xy)*vec2(uAspect, 1.0);
    float dd = length(fd);
    float above = 1.0 + 1.6*max(0.0, vUv.y - uFlash[i].y);
    cloudGlow += uFlashCol[i]*fi*exp(-dd*3.0)*above;
    hazeGlow += uFlashCol[i]*fi*(0.16*exp(-dd*dd*26.0) + 0.030*exp(-dd*3.5));
  }
  cloudCol += cloudGlow*(0.10 + 0.30*dens);
  col = mix(col, cloudCol, dens*0.85);
  col += hazeGlow;
  col *= uHdr;
  // skyline silhouette; windows (bright pixels) flicker and switch over time
  vec4 city = texture(uSky, vUv);
  vec3 winC = max(city.rgb - 0.14, vec3(0.0));
  vec2 wc = floor(vUv*uRes/9.0);
  float wh = hash21(wc + 13.7);
  float slot = floor(uTime/(18.0 + 50.0*fract(wh*31.0)) + wh*40.0);
  float on = 0.12 + 0.88*step(0.22, hash21(wc + slot*0.137));
  float shim = 0.82 + 0.18*sin(uTime*(1.0 + 6.0*fract(wh*77.0)) + wh*50.0);
  vec3 cityCol = (city.rgb - winC + winC*1.7*on*shim)*uHdr;
  for (int i = 0; i < ${FLASH_MAX}; i++) {
    float fi = uFlash[i].z;
    if (fi <= 0.001) continue;
    float dd = length((vUv - uFlash[i].xy)*vec2(uAspect, 1.0));
    cityCol += uFlashCol[i]*fi*(exp(-dd*4.0)*0.05 + exp(-dd*28.0)*0.35)*uHdr;
  }
  col = mix(col, cityCol, city.a);
  o = vec4(col, 1.0);
}`;

const ADD_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTrail, uB0, uB1, uB2, uB3, uB4, uB5;
uniform float uBloom;
void main(){
  vec3 c = texture(uTrail, vUv).rgb;
  vec3 b = texture(uB0, vUv).rgb*0.25 + texture(uB1, vUv).rgb*0.32
         + texture(uB2, vUv).rgb*0.40 + texture(uB3, vUv).rgb*0.50
         + texture(uB4, vUv).rgb*0.62 + texture(uB5, vUv).rgb*0.75;
  o = vec4(c + b*uBloom, 1.0);
}`;

const SMOKE_VS = `#version 300 es
layout(location=0) in vec2 aQuad;
layout(location=1) in vec2 aCtr;
layout(location=2) in float aSize;
layout(location=3) in float aSeed;
layout(location=4) in vec4 aCol;
layout(location=5) in vec2 aDir; // direction * stretch; (1,0) = round
uniform vec2 uViewport;
out vec2 vUv; out float vSeed; out vec4 vCol;
void main(){
  vUv = aQuad; vSeed = aSeed; vCol = aCol;
  float st = max(length(aDir), 0.0001);
  vec2 t = aDir / st;
  vec2 n2 = vec2(-t.y, t.x);
  vec2 offPx = (aQuad.x*t*st + aQuad.y*n2)*aSize;
  gl_Position = vec4(aCtr + offPx/uViewport*2.0, 0.0, 1.0);
}`;

const SMOKE_FS = `#version 300 es
precision highp float;
in vec2 vUv; in float vSeed; in vec4 vCol;
uniform float uTime;
out vec4 o;
${NOISE_GLSL}
void main(){
  float r = length(vUv);
  float n = fbm(vUv*2.4 + vec2(vSeed*37.0, vSeed*11.0)
              + uTime*(0.03 + fract(vSeed*7.31)*0.06));
  float edge = r + (n - 0.5)*0.9;
  float dens = smoothstep(0.95, 0.25, edge);
  float al = vCol.a*dens;
  o = vec4(vCol.rgb*al, al);
}`;

const FINAL_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uScene;
uniform sampler2D uCrowd;
uniform float uTime, uHorizon, uExposure, uFlashAmb;
uniform vec2 uShake, uRes;
uniform vec3 uPhone[6];
uniform vec4 uRipple[8];
${NOISE_GLSL}
vec3 aces(vec3 x){ return clamp((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14), 0.0, 1.0); }
void main(){
  vec2 uv = vUv + uShake;
  vec3 c;
  if (uv.y >= uHorizon) {
    c = texture(uScene, uv).rgb;
  } else {
    // water: mirror about the horizon with wobble + vertical smear
    float d = clamp((uHorizon - uv.y)/uHorizon, 0.0, 1.0);
    float n  = vnoise(vec2(uv.x*60.0, uv.y*160.0 - uTime*0.35));
    float n2 = vnoise(vec2(uv.x*230.0 + 31.7, uv.y*420.0 - uTime*1.1));
    float rip = (n - 0.5)*0.012*d + (n2 - 0.5)*0.006*(0.25 + d)
              + sin(uv.x*90.0 + uTime*0.9)*0.0012;
    // live ripple rings: ellipses foreshortened onto the water plane,
    // flatter and fainter the closer they sit to the horizon
    float glint = 0.0;
    for (int i = 0; i < 8; i++) {
      float ra = uRipple[i].z;
      if (ra <= 0.001) continue;
      float fl = mix(4.0, 14.0, uRipple[i].y/uHorizon);
      vec2 rd = vec2((uv.x - uRipple[i].x)*(uRes.x/uRes.y), (uv.y - uRipple[i].y)*fl);
      float dist = length(rd);
      float front = dist - uRipple[i].w*0.10;
      float wave = sin(front*70.0)*exp(-front*front*700.0)
                 + 0.4*sin(front*45.0)*exp(-front*front*220.0);
      float att = ra*(1.0 - 0.55*uRipple[i].y/uHorizon);
      rip += wave*att*0.010;
      glint += wave*att;
    }
    float ry = uHorizon + (uHorizon - uv.y)*(1.0 + 0.10*d);
    vec2 b = vec2(uv.x + rip, ry + rip*0.8);
    vec3 refl = texture(uScene, b).rgb*0.5
              + texture(uScene, b + vec2(0.0, 0.018*d)).rgb*0.3
              + texture(uScene, b + vec2(0.0, 0.045*d)).rgb*0.2;
    c = refl*(0.85 - 0.50*d) + vec3(0.004,0.0065,0.011)*(0.35 + 0.65*d);
    c += vec3(0.45, 0.55, 0.65)*glint*0.03;
  }
  c *= uExposure;
  c = aces(c);
  float lum = dot(c, vec3(0.2126,0.7152,0.0722));
  c = mix(vec3(lum), c, 1.06);
  vec2 q = vUv - 0.5;
  c *= 1.0 - 0.30*smoothstep(0.32, 0.78, dot(q,q)*1.6);
  // spectators on the near shore, faintly rim-lit by the bursts
  vec4 crowd = texture(uCrowd, vUv);
  vec3 cc = vec3(0.010, 0.012, 0.018) + vec3(0.5, 0.45, 0.4)*uFlashAmb*0.05;
  c = mix(c, cc, crowd.a);
  for (int i = 0; i < 6; i++) {
    float pI = uPhone[i].z;
    if (pI <= 0.001) continue;
    float pd = length((vUv - uPhone[i].xy)*vec2(uRes.x/uRes.y, 1.0));
    c += vec3(0.85, 0.92, 1.0)*pI*(exp(-pd*pd*30000.0) + 0.05*exp(-pd*120.0));
  }
  c += (hash21(vUv*uRes + fract(uTime)*7.0) - 0.5)*0.005;
  o = vec4(pow(max(c, 0.0), vec3(1.0/2.2)), 1.0);
}`;

const progDecay = program(QUAD_VS, DECAY_FS);
const progPoint = program(POINT_VS, POINT_FS);
const progBright = program(QUAD_VS, BRIGHT_FS);
const progDown = program(QUAD_VS, DOWN_FS);
const progBlur = program(QUAD_VS, BLUR_FS);
const progComp = program(QUAD_VS, COMP_FS);
const progAdd = program(QUAD_VS, ADD_FS);
const progSmoke = program(SMOKE_VS, SMOKE_FS);
const progFinal = program(QUAD_VS, FINAL_FS);

// static sampler bindings
gl.useProgram(progDecay.p); gl.uniform1i(progDecay.u.uTex, 0);
gl.useProgram(progBright.p); gl.uniform1i(progBright.u.uTex, 0);
gl.useProgram(progDown.p); gl.uniform1i(progDown.u.uTex, 0);
gl.useProgram(progBlur.p); gl.uniform1i(progBlur.u.uTex, 0);
gl.useProgram(progComp.p); gl.uniform1i(progComp.u.uSky, 0);
gl.useProgram(progAdd.p);
gl.uniform1i(progAdd.u.uTrail, 0);
['uB0','uB1','uB2','uB3','uB4','uB5'].forEach((n2, i) => gl.uniform1i(progAdd.u[n2], i + 1));
gl.useProgram(progFinal.p);
gl.uniform1i(progFinal.u.uScene, 0);
gl.uniform1i(progFinal.u.uCrowd, 1);

// ---------------------------------------------------------------- targets
let fmtInternal = hasFloat ? gl.RGBA16F : gl.RGBA8;
let fmtType = hasFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;

function makeTarget(w, h) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, fmtInternal, w, h, 0, gl.RGBA, fmtType, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE && hasFloat) {
    // float not renderable after all — fall back to LDR and rebuild this target
    fmtInternal = gl.RGBA8; fmtType = gl.UNSIGNED_BYTE;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, fmtInternal, w, h, 0, gl.RGBA, fmtType, null);
  }
  return { tex, fbo, w, h };
}
function freeTarget(t) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); }

let trailA = null, trailB = null, sceneT = null;
const bloom = []; // [{a,b}]

function buildTargets() {
  if (trailA) { freeTarget(trailA); freeTarget(trailB); freeTarget(sceneT); bloom.forEach(l => { freeTarget(l.a); freeTarget(l.b); }); bloom.length = 0; }
  trailA = makeTarget(devW, devH);
  trailB = makeTarget(devW, devH);
  sceneT = makeTarget(devW, devH);
  for (let i = 0; i < BLOOM_LEVELS; i++) {
    const w = Math.max(4, devW >> (i + 1)), h = Math.max(4, devH >> (i + 1));
    bloom.push({ a: makeTarget(w, h), b: makeTarget(w, h) });
  }
  for (const t of [trailA, trailB, sceneT]) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo);
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  }
}

const emptyVAO = gl.createVertexArray();
function drawQuad() { gl.bindVertexArray(emptyVAO); gl.drawArrays(gl.TRIANGLES, 0, 3); }
function bindT(t, unit) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t.tex); }
function target(t) { gl.bindFramebuffer(gl.FRAMEBUFFER, t ? t.fbo : null); gl.viewport(0, 0, t ? t.w : devW, t ? t.h : devH); }

// ---------------------------------------------------------------- launch barges
const BARGES = [];
function buildBarges() {
  BARGES.length = 0;
  const fr = [-0.38, -0.20, 0.0, 0.20, 0.38];
  const zs = [160, 420, 260, 500, 200];
  for (let i = 0; i < fr.length; i++) BARGES.push({ x: fr[i] * cssW * 0.9, z: zs[i] });
}

// ---------------------------------------------------------------- skyline
const skyTex = gl.createTexture();
function buildSkyline() {
  const w = devW, h = devH, hz = Math.round(h * HORIZON);
  const sc = w / 1600;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const x2 = c.getContext('2d');
  x2.clearRect(0, 0, w, h);
  // far ridge of buildings, hazier
  x2.fillStyle = '#0e1422';
  let x = -10;
  while (x < w) {
    const bw = rr(40, 120) * sc, bh = rr(0.018, 0.05) * h;
    x2.fillRect(x, hz - bh, bw + 2, bh + 2);
    x += bw + rr(0, 14) * sc;
  }
  // near silhouettes with windows
  x = -10;
  while (x < w) {
    const bw = rr(28, 86) * sc;
    const tall = R() < 0.13;
    const bh = (tall ? rr(0.085, 0.145) : rr(0.028, 0.075)) * h;
    x2.fillStyle = '#070a11';
    x2.fillRect(x, hz - bh, bw + 2, bh + 2);
    if (R() < 0.4) {
      const sw = bw * rr(0.3, 0.6);
      x2.fillRect(x + (bw - sw) / 2, hz - bh - rr(6, 18) * sc, sw, 22 * sc);
    }
    if (tall && R() < 0.75) {
      const ax = x + bw / 2;
      const ah = rr(16, 34) * sc;
      x2.fillRect(ax, hz - bh - ah, Math.max(1, 1.6 * sc), ah);
      x2.fillStyle = '#8a2222';
      const s2 = Math.max(1.5, 2.6 * sc);
      x2.fillRect(ax - s2 / 2 + 0.8 * sc, hz - bh - ah - s2, s2, s2);
    }
    // windows
    const cols = Math.floor(bw / (8 * sc)), rows = Math.floor(bh / (10 * sc));
    for (let cy = 0; cy < rows; cy++) {
      for (let cx = 0; cx < cols; cx++) {
        if (R() > 0.055) continue;
        x2.globalAlpha = rr(0.35, 0.95);
        x2.fillStyle = R() < 0.7 ? '#6e5a33' : '#46506b';
        x2.fillRect(x + (cx + 0.35) * 8 * sc, hz - bh + (cy + 0.35) * 10 * sc,
                    Math.max(1, 2.6 * sc), Math.max(1, 3.4 * sc));
        x2.globalAlpha = 1;
      }
    }
    x += bw + rr(0, 7) * sc;
  }
  // mortar barges riding the waterline, in front of the city
  for (const b of BARGES) {
    const s = FOV / (FOV + b.z);
    const bx = (cssW * 0.5 + b.x * s) * dprQ;
    const bw2 = 150 * s * dprQ, bh2 = 14 * s * dprQ;
    x2.fillStyle = '#04060b';
    x2.fillRect(bx - bw2 / 2, hz - bh2, bw2, bh2);
    x2.fillRect(bx - bw2 / 2 + bw2 * 0.06, hz - bh2 - 8 * s * dprQ, bw2 * 0.16, 8 * s * dprQ);
    for (let m = 0; m < 6; m++) {
      const mx = bx - bw2 * 0.18 + m * bw2 * 0.07;
      x2.fillRect(mx, hz - bh2 - 10 * s * dprQ, Math.max(1, 2.2 * s * dprQ), 10 * s * dprQ);
    }
    x2.fillRect(bx + bw2 * 0.30, hz - bh2 - 16 * s * dprQ, Math.max(1, 1.4 * s * dprQ), 16 * s * dprQ);
    x2.fillStyle = '#b03030';
    const ls = Math.max(1.5, 2.4 * s * dprQ);
    x2.fillRect(bx + bw2 * 0.30 - ls / 4, hz - bh2 - 17 * s * dprQ - ls, ls, ls);
  }
  gl.bindTexture(gl.TEXTURE_2D, skyTex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}

// ---------------------------------------------------------------- crowd
const crowdTex = gl.createTexture();
function buildCrowd() {
  const w = devW, h = devH;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const x2 = c.getContext('2d');
  const sc = w / 1600;
  // three rows of spectators on the near shore, back to front
  const rows = [
    { y: h * 0.955, r: 7, col: '#030508' },
    { y: h * 0.975, r: 9, col: '#020306' },
    { y: h * 1.000, r: 12, col: '#010204' },
  ];
  for (const row of rows) {
    let x = -20;
    x2.fillStyle = row.col;
    while (x < w + 20) {
      if (R() < 0.12) { x += rr(30, 90) * sc; continue; }
      const r = rr(row.r * 0.8, row.r * 1.25) * sc * 1.6;
      const hy = row.y - r * 1.6;
      x2.beginPath(); x2.arc(x, hy, r, 0, TAU); x2.fill();
      x2.fillRect(x - r * 1.7, hy + r * 0.55, r * 3.4, h - (hy + r * 0.55) + 2);
      if (R() < 0.10) { // arm holding a phone up
        const ax = x + (R() < 0.5 ? -1 : 1) * r * rr(0.9, 1.3);
        x2.fillRect(ax - r * 0.16, hy - r * 2.1, r * 0.32, r * 1.6);
        x2.fillRect(ax - r * 0.45, hy - r * 2.55, r * 0.9, r * 0.55);
      }
      x += rr(2.2, 3.6) * r;
    }
  }
  gl.bindTexture(gl.TEXTURE_2D, crowdTex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}

// phone camera flashes in the crowd, swelling after big bursts
const phones = [];
let phoneBoost = 0;
const phoneArr = new Float32Array(18);
function updatePhones(dt) {
  phoneBoost *= Math.exp(-dt * 0.5);
  if (phones.length < 6 && R() < (0.4 + phoneBoost * 1.5) * dt) {
    phones.push({
      u: R(), v: rr(0.03, 0.075), t: 0, env: 0,
      dur: R() < 0.25 ? rr(1.5, 3.5) : rr(0.4, 1.0), i: rr(0.5, 1)
    });
  }
  phoneArr.fill(0);
  for (let i = phones.length - 1; i >= 0; i--) {
    const p = phones[i];
    p.t += dt;
    if (p.t > p.dur) { phones.splice(i, 1); continue; }
    p.env = Math.min(1, p.t / 0.08) * Math.min(1, (p.dur - p.t) / 0.15);
  }
  for (let i = 0; i < Math.min(6, phones.length); i++) {
    phoneArr[i * 3] = phones[i].u;
    phoneArr[i * 3 + 1] = phones[i].v;
    phoneArr[i * 3 + 2] = phones[i].i * phones[i].env;
  }
}

// ---------------------------------------------------------------- particles
const F32 = (n) => new Float32Array(n);
const P = {
  x: F32(PN), y: F32(PN), z: F32(PN),
  vx: F32(PN), vy: F32(PN), vz: F32(PN),
  life: F32(PN), max: F32(PN),
  r: F32(PN), g: F32(PN), b: F32(PN),
  size: F32(PN), bri: F32(PN), drag: F32(PN), grav: F32(PN),
  mode: new Uint8Array(PN), freq: F32(PN), phase: F32(PN),
  emit: F32(PN), eacc: F32(PN), tlife: F32(PN),
  split: F32(PN), crackle: new Uint8Array(PN), cool: F32(PN),
  r2: F32(PN), g2: F32(PN), b2: F32(PN), swap: F32(PN),
  n: 0
};
const PFIELDS = ['x','y','z','vx','vy','vz','life','max','r','g','b','size','bri','drag','grav','mode','freq','phase','emit','eacc','tlife','split','crackle','cool','r2','g2','b2','swap'];

function pspawn(x, y, z, vx, vy, vz, life, r, g, b, size, bri, drag, grav, mode, freq, emit, tlife, split, crk, cool) {
  if (P.n >= PN) return -1;
  const i = P.n++;
  P.x[i] = x; P.y[i] = y; P.z[i] = z;
  P.vx[i] = vx; P.vy[i] = vy; P.vz[i] = vz;
  P.life[i] = life; P.max[i] = life;
  P.r[i] = r; P.g[i] = g; P.b[i] = b;
  P.size[i] = size; P.bri[i] = bri * HDR; P.drag[i] = drag; P.grav[i] = grav;
  P.mode[i] = mode; P.freq[i] = freq; P.phase[i] = R() * TAU;
  P.emit[i] = emit; P.eacc[i] = 0; P.tlife[i] = tlife;
  P.split[i] = split; P.crackle[i] = crk; P.cool[i] = cool;
  P.swap[i] = 0;
  return i;
}
function pkill(i) {
  const j = --P.n;
  if (i !== j) for (const f of PFIELDS) P[f][i] = P[f][j];
}
function spawnScale() {
  return clamp((PN * 0.92 - P.n) / (PN * 0.45), 0.15, 1) * qualityScale;
}

const vboData = F32(PN * 6);
const particleVBO = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, particleVBO);
gl.bufferData(gl.ARRAY_BUFFER, vboData.byteLength, gl.DYNAMIC_DRAW);
const particleVAO = gl.createVertexArray();
gl.bindVertexArray(particleVAO);
gl.bindBuffer(gl.ARRAY_BUFFER, particleVBO);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 24, 0);
gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 8);
gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 24, 20);
gl.bindVertexArray(null);

function doSplit(i) {
  const n = ri(4, 6);
  const cr = P.r[i], cg = P.g[i], cb = P.b[i];
  for (let k = 0; k < n; k++) {
    const d = [0, 0, 0]; sphereDir(d);
    const v = rr(120, 210);
    pspawn(P.x[i], P.y[i], P.z[i],
      P.vx[i] * 0.3 + d[0] * v, P.vy[i] * 0.3 + d[1] * v, P.vz[i] * 0.3 + d[2] * v,
      rr(0.6, 1.0), cr, cg, cb, rr(1.6, 2.2), rr(3, 5), 2.6, 1.0, 0, 0, 0, 0, 0, 0, 9);
  }
  // little pop flash
  pspawn(P.x[i], P.y[i], P.z[i], 0, 0, 0, 0.09, 1, 0.95, 0.85, 16, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0);
}

function updateParticles(dt, t) {
  let m = 0;
  const W = cssW, H = cssH, hp = horizonPx;
  for (let i = 0; i < P.n;) {
    const life = P.life[i] - dt;
    if (life <= 0) { pkill(i); continue; }
    P.life[i] = life;
    const max = P.max[i], lf = life / max, age = max - life;

    if (P.split[i] > 0 && age >= P.split[i]) { doSplit(i); pkill(i); continue; }

    const dr = Math.exp(-P.drag[i] * dt);
    let vx = P.vx[i] * dr, vy = P.vy[i] * dr, vz = P.vz[i] * dr;
    vy -= G * P.grav[i] * dt;
    vx += wind * 0.05 * dt;
    P.vx[i] = vx; P.vy[i] = vy; P.vz[i] = vz;
    const x = (P.x[i] += vx * dt);
    const y = (P.y[i] += vy * dt);
    const z = (P.z[i] += vz * dt);
    if (y < -90 || z < -FOV * 0.85) {
      // spent stars dimple the water where they land
      if (y < -90 && ripples.length < 6 && R() < 0.04) addRipple(x, z, 0.12);
      pkill(i); continue;
    }

    // trail spark emission (chrysanthemum / willow / palm comets)
    if (P.emit[i] > 0) {
      P.eacc[i] += P.emit[i] * dt * spawnScale();
      while (P.eacc[i] >= 1) {
        P.eacc[i] -= 1;
        const shimmer = R() < 0.5;
        pspawn(x + rr(-2, 2), y + rr(-2, 2), z + rr(-2, 2),
          vx * 0.22 + rr(-16, 16), vy * 0.22 + rr(-16, 16), vz * 0.22 + rr(-16, 16),
          P.tlife[i] * rr(0.6, 1.4),
          P.r[i] * 0.92, P.g[i] * 0.86, P.b[i] * 0.8,
          rr(1.2, 1.9), rr(0.8, 1.6), 1.8, 0.55,
          shimmer ? 2 : 0, rr(20, 40), 0, 0, 0, 0, 99);
      }
    }
    // crackle fizz near burnout
    if (P.crackle[i] && lf < 0.42 && R() < dt * 26) {
      pspawn(x, y, z, rr(-40, 40), rr(-40, 40), rr(-40, 40),
        rr(0.05, 0.14), 1, 0.86, 0.62, 1.5, rr(2.5, 4.5), 1, 1, 0, 0, 0, 0, 0, 0, 0);
    }

    // brightness profile
    let b = P.bri[i];
    if (lf < 0.32) b *= lf / 0.32;
    const md = P.mode[i];
    if (md === 1) b *= Math.sin(t * P.freq[i] + P.phase[i]) > 0.15 ? 1.0 : 0.04;
    else if (md === 2) b *= 0.62 + 0.38 * Math.sin(t * P.freq[i] + P.phase[i]);

    // white-hot → salt color, then ember (with optional mid-flight color swap)
    const cw = Math.min(1, age * P.cool[i]);
    let baseR = P.r[i], baseG = P.g[i], baseB = P.b[i];
    const sw = P.swap[i];
    if (sw > 0 && age > sw) {
      const f = Math.min(1, (age - sw) / 0.12);
      baseR += (P.r2[i] - baseR) * f;
      baseG += (P.g2[i] - baseG) * f;
      baseB += (P.b2[i] - baseB) * f;
      b *= 1 + 1.4 * Math.exp(-(age - sw) * 9); // re-ignition flare
    }
    let cr = 1 + (baseR - 1) * cw;
    let cg = 1 + (baseG - 1) * cw;
    let cb = 1 + (baseB - 1) * cw;
    if (lf < 0.18) { const e = lf / 0.18; cg *= 0.5 + 0.5 * e; cb *= 0.3 + 0.7 * e; }

    // project
    const s = FOV / (FOV + z);
    const sx = W * 0.5 + x * s;
    const sy = hp - y * s;
    if (sx < -50 || sx > W + 50 || sy < -50 || sy > H + 50) { i++; continue; }
    let psz = P.size[i] * s * dprQ * qualityScale;
    let comp = 1;
    if (psz < 1.5) { comp = psz / 1.5; comp *= comp; psz = 1.5; }
    const o = m * 6;
    vboData[o] = sx / W * 2 - 1;
    vboData[o + 1] = 1 - sy / H * 2;
    const bb = b * comp;
    vboData[o + 2] = cr * bb; vboData[o + 3] = cg * bb; vboData[o + 4] = cb * bb;
    vboData[o + 5] = Math.min(psz, MAX_POINT);
    m++; i++;
  }
  return m;
}

// ---------------------------------------------------------------- flashes
const flashes = []; // {wx,wy,wz, u,v, i, col:[r,g,b]}
const flashPosArr = F32(FLASH_MAX * 4);
const flashColArr = F32(FLASH_MAX * 3);
function addFlash(wx, wy, wz, intensity, col) {
  const s = FOV / (FOV + wz);
  flashes.push({
    wx, wy, wz,
    u: (cssW * 0.5 + wx * s) / cssW,
    v: 1 - (horizonPx - wy * s) / cssH,
    i: intensity, col
  });
}
function updateFlashes(dt) {
  for (let i = flashes.length - 1; i >= 0; i--) {
    flashes[i].i *= Math.exp(-dt * 7);
    if (flashes[i].i < 0.004) flashes.splice(i, 1);
  }
  flashes.sort((a, b) => b.i - a.i);
  flashPosArr.fill(0); flashColArr.fill(0);
  const n = Math.min(FLASH_MAX, flashes.length);
  for (let i = 0; i < n; i++) {
    const f = flashes[i];
    flashPosArr[i * 4] = f.u; flashPosArr[i * 4 + 1] = f.v;
    flashPosArr[i * 4 + 2] = f.i; flashPosArr[i * 4 + 3] = 0.35;
    flashColArr[i * 3] = f.col[0]; flashColArr[i * 3 + 1] = f.col[1]; flashColArr[i * 3 + 2] = f.col[2];
  }
}

// ---------------------------------------------------------------- smoke
const smoke = []; // {x,y,z,vx,vy,vz,size,grow,life,max,a0,seed}
const smokeData = F32(SMOKE_MAX * 10);
const smokeQuad = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, smokeQuad);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
const smokeInst = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, smokeInst);
gl.bufferData(gl.ARRAY_BUFFER, smokeData.byteLength, gl.DYNAMIC_DRAW);
const smokeVAO = gl.createVertexArray();
gl.bindVertexArray(smokeVAO);
gl.bindBuffer(gl.ARRAY_BUFFER, smokeQuad);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
gl.bindBuffer(gl.ARRAY_BUFFER, smokeInst);
gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 40, 0); gl.vertexAttribDivisor(1, 1);
gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 40, 8); gl.vertexAttribDivisor(2, 1);
gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 40, 12); gl.vertexAttribDivisor(3, 1);
gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 40, 16); gl.vertexAttribDivisor(4, 1);
gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 2, gl.FLOAT, false, 40, 32); gl.vertexAttribDivisor(5, 1);
gl.bindVertexArray(null);

function addSmoke(x, y, z, count, sizeMul) {
  for (let k = 0; k < count; k++) {
    if (smoke.length >= SMOKE_MAX) smoke.shift();
    const d = [0, 0, 0]; sphereDir(d);
    smoke.push({
      x: x + d[0] * 30, y: y + d[1] * 30, z: z + d[2] * 30,
      vx: d[0] * 12, vy: rr(4, 18), vz: d[2] * 12,
      size: rr(60, 110) * sizeMul, grow: rr(22, 40),
      life: rr(8, 15), max: 0, a0: rr(0.09, 0.16), seed: R()
    });
    smoke[smoke.length - 1].max = smoke[smoke.length - 1].life;
  }
}
// smoke ribbon shed along a flight path: dense small puffs stretched
// along the motion direction so they fuse into a continuous column,
// glowing warm at the motor and cooling to faint gray
function trailSmoke(x, y, z, vx, vy, vz, mul) {
  if (smoke.length >= SMOKE_MAX) smoke.shift();
  const life = rr(2.5, 5);
  smoke.push({
    x: x + rr(-2, 2), y: y + rr(-2, 2), z: z + rr(-2, 2),
    vx: vx * 0.03 + rr(-3, 3), vy: vy * 0.03 + rr(2, 7), vz: vz * 0.03,
    size: rr(7, 12) * mul, grow: rr(7, 12),
    life, max: life, a0: rr(0.05, 0.085), seed: R(),
    in: 0.1, hot: rr(0.3, 0.55), amb: 0.55,
    st: rr(2.0, 3.2), dvx: vx, dvy: vy
  });
}
function updateSmoke(dt) {
  let m = 0;
  for (let i = smoke.length - 1; i >= 0; i--) {
    const s = smoke[i];
    s.life -= dt;
    if (s.life <= 0) { smoke.splice(i, 1); continue; }
    s.vx += (wind - s.vx) * 0.25 * dt;
    s.x += s.vx * dt; s.y += s.vy * dt; s.z += s.vz * dt;
    s.size += s.grow * dt; s.grow *= Math.exp(-dt * 0.25);

    const pr = FOV / (FOV + s.z);
    const sx = cssW * 0.5 + s.x * pr, sy = horizonPx - s.y * pr;
    const pxSize = s.size * pr * dprQ;
    if (sx < -pxSize || sx > cssW + pxSize || sy < -pxSize || sy > cssH + pxSize) continue;
    if (m >= SMOKE_MAX) break;

    // lit by moonlit night ambient + nearby flashes
    const ambF = s.amb || 1;
    let lr = 0.052 * ambF, lg = 0.058 * ambF, lb = 0.075 * ambF;
    for (const f of flashes) {
      const dx = s.x - f.wx, dy = s.y - f.wy, dz = s.z - f.wz;
      const L = f.i / (1 + (dx * dx + dy * dy + dz * dz) / (260 * 260));
      lr += f.col[0] * L * 0.45; lg += f.col[1] * L * 0.45; lb += f.col[2] * L * 0.45;
    }
    const lf = s.life / s.max;
    const ageS = s.max - s.life;
    // fresh motor smoke glows warm, cooling to gray
    if (s.hot) {
      const h = s.hot * Math.exp(-ageS * 1.8);
      lr += h; lg += h * 0.55; lb += h * 0.22;
    }
    const a = s.a0 * Math.min(1, ageS / (s.in || 1.2)) * Math.pow(lf, 1.3);
    // ribbon segments orient along their source velocity, relaxing to round
    let tx = 1, ty = 0, st = 1;
    if (s.st) {
      st = 1 + (s.st - 1) * Math.exp(-ageS * 0.5);
      const dl = Math.hypot(s.dvx, s.dvy) || 1;
      tx = s.dvx / dl; ty = s.dvy / dl;
    }
    const o = m * 10;
    smokeData[o] = sx / cssW * 2 - 1;
    smokeData[o + 1] = 1 - sy / cssH * 2;
    smokeData[o + 2] = pxSize;
    smokeData[o + 3] = s.seed;
    smokeData[o + 4] = lr * HDR; smokeData[o + 5] = lg * HDR; smokeData[o + 6] = lb * HDR;
    smokeData[o + 7] = a;
    smokeData[o + 8] = tx * st;
    smokeData[o + 9] = ty * st;
    m++;
  }
  return m;
}

// ---------------------------------------------------------------- effects
function sphereDir(out) {
  const u = R() * 2 - 1, ph = R() * TAU, s = Math.sqrt(1 - u * u);
  out[0] = s * Math.cos(ph); out[1] = u; out[2] = s * Math.sin(ph);
}
const PALETTES = [
  [1.00, 0.22, 0.12], // strontium red
  [1.00, 0.45, 0.13], // amber
  [1.00, 0.72, 0.28], // gold
  [0.30, 1.00, 0.38], // barium green
  [0.25, 0.55, 1.00], // copper blue
  [0.62, 0.35, 1.00], // violet
  [1.00, 0.30, 0.55], // pink
  [0.55, 0.95, 1.00], // ice
  [0.95, 0.97, 1.00], // silver
  [0.45, 1.00, 0.78], // aqua
];
const GOLD = PALETTES[2];
function jit(c) { const j = rr(0.93, 1.07); return [Math.min(1, c[0] * j), Math.min(1, c[1] * j), Math.min(1, c[2] * j)]; }

function fireball(sh, mul) {
  pspawn(sh.x, sh.y, sh.z, sh.vx * 0.2, sh.vy * 0.2, sh.vz * 0.2,
    0.14, 1, 0.93, 0.82, 80 * sh.size * (mul || 1), 26, 0, 0, 0, 0, 0, 0, 0, 0, 0);
}

function burstSphere(sh, n, v0, opts) {
  n = Math.round(n * sh.size * spawnScale());
  const d = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    sphereDir(d);
    const v = v0 * sh.size * (0.82 + 0.18 * R()) * (R() < 0.07 ? rr(0.3, 0.6) : 1);
    const c = jit(opts.col);
    const idx = pspawn(sh.x, sh.y, sh.z,
      sh.vx * 0.18 + d[0] * v, sh.vy * 0.18 + d[1] * v, sh.vz * 0.18 + d[2] * v,
      rr(opts.life[0], opts.life[1]),
      c[0], c[1], c[2],
      rr(opts.sizePt[0], opts.sizePt[1]), rr(opts.bri[0], opts.bri[1]),
      opts.drag, rr(opts.grav * 0.85, opts.grav * 1.15),
      opts.mode || (R() < (opts.shimmer || 0) ? 2 : 0), rr(15, 30),
      opts.emit || 0, opts.tlife || 0, 0, opts.crackle || 0, opts.cool != null ? opts.cool : rr(4, 7));
    if (idx >= 0 && opts.swap) {
      const c2 = jit(opts.col2 || sh.col2);
      P.r2[idx] = c2[0]; P.g2[idx] = c2[1]; P.b2[idx] = c2[2];
      P.swap[idx] = opts.swap * rr(0.85, 1.15);
    }
  }
}

const EFFECTS = [
  { name: 'peony', w: (e) => 1.0, boom: 1.0,
    fn(sh) {
      burstSphere(sh, 340, 760, { col: sh.col, life: [1.2, 1.9], sizePt: [1.9, 2.8], bri: [3.6, 5.6], drag: 3.0, grav: 0.95, shimmer: 0.2 });
      if (R() < 0.5) burstSphere(sh, 90, 260, { col: sh.col2, life: [0.9, 1.3], sizePt: [1.8, 2.4], bri: [3.8, 5.4], drag: 3.2, grav: 0.9, cool: 9 });
    } },
  { name: 'chrysanthemum', w: (e) => 0.8, boom: 1.0,
    fn(sh) {
      burstSphere(sh, 260, 700, { col: sh.col, life: [1.6, 2.3], sizePt: [1.9, 2.7], bri: [3.0, 4.6], drag: 2.6, grav: 1.0, emit: rr(8, 13), tlife: 0.45 });
    } },
  { name: 'willow', w: (e) => 0.55, boom: 1.05,
    fn(sh) {
      burstSphere(sh, 240, 540, { col: GOLD, life: [3.2, 4.6], sizePt: [1.7, 2.4], bri: [2.4, 3.4], drag: 1.3, grav: 1.25, emit: rr(10, 16), tlife: 0.9, cool: 2 });
    } },
  { name: 'palm', w: (e) => 0.45, boom: 1.0,
    fn(sh) {
      const n = ri(8, 12), d = [0, 0, 0];
      for (let i = 0; i < n; i++) {
        sphereDir(d); d[1] = Math.abs(d[1]) * 0.9 + 0.35;
        const il = 1 / Math.hypot(d[0], d[1], d[2]);
        const v = rr(290, 430) * sh.size;
        pspawn(sh.x, sh.y, sh.z, d[0] * v * il, d[1] * v * il, d[2] * v * il,
          rr(1.4, 1.9), GOLD[0], GOLD[1], GOLD[2], 3.6, 7.5, 1.7, 1.05, 0, 0, 46, 1.1, 0, 0, 3);
      }
      burstSphere(sh, 70, 230, { col: GOLD, life: [0.7, 1.1], sizePt: [1.5, 2], bri: [2, 3], drag: 3, grav: 0.9 });
    } },
  { name: 'ring', w: (e) => 0.35, boom: 0.95,
    fn(sh) {
      const n = Math.round(110 * sh.size * spawnScale());
      const nrm = [0, 0, 0]; sphereDir(nrm);
      let ux = -nrm[1], uy = nrm[0], uz = 0;
      const ul = Math.hypot(ux, uy, uz) || 1; ux /= ul; uy /= ul; uz /= ul;
      const wx = nrm[1] * uz - nrm[2] * uy, wy = nrm[2] * ux - nrm[0] * uz, wz = nrm[0] * uy - nrm[1] * ux;
      for (let i = 0; i < n; i++) {
        const th = (i / n) * TAU + rr(-0.02, 0.02);
        const v = 600 * sh.size * rr(0.96, 1.04);
        const c = jit(sh.col);
        pspawn(sh.x, sh.y, sh.z,
          (Math.cos(th) * ux + Math.sin(th) * wx) * v,
          (Math.cos(th) * uy + Math.sin(th) * wy) * v,
          (Math.cos(th) * uz + Math.sin(th) * wz) * v,
          rr(1.0, 1.5), c[0], c[1], c[2], rr(1.9, 2.5), rr(3.5, 5), 2.9, 0.9, 0, 0, 0, 0, 0, 0, 8);
      }
    } },
  { name: 'crossette', w: (e) => 0.4, boom: 0.95,
    fn(sh) {
      const n = Math.round(26 * sh.size * spawnScale()), d = [0, 0, 0];
      for (let i = 0; i < n; i++) {
        sphereDir(d);
        const v = rr(360, 460) * sh.size;
        const c = jit(sh.col);
        pspawn(sh.x, sh.y, sh.z, d[0] * v, d[1] * v, d[2] * v,
          1.6, c[0], c[1], c[2], 2.8, 5, 2.4, 0.9, 0, 0, 0, 0, rr(0.55, 0.85), 0, 6);
      }
    } },
  { name: 'strobe', w: (e) => 0.35, boom: 0.9,
    fn(sh) {
      const col = R() < 0.5 ? PALETTES[8] : PALETTES[7];
      burstSphere(sh, 190, 480, { col, life: [2.6, 4.2], sizePt: [1.8, 2.4], bri: [4.0, 5.6], drag: 2.8, grav: 0.4, mode: 1, cool: 99 });
    } },
  { name: 'horsetail', w: (e) => 0.3, boom: 0.85,
    fn(sh) {
      const n = ri(7, 10), d = [0, 0, 0];
      for (let i = 0; i < n; i++) {
        sphereDir(d); d[1] = d[1] * 0.4 + 0.2;
        const v = rr(60, 140);
        pspawn(sh.x, sh.y, sh.z, d[0] * v, d[1] * v, d[2] * v,
          rr(2.2, 3.0), 1, 0.55, 0.16, 3.2, 5.5, 1.1, 1.5, 0, 0, 55, rr(0.8, 1.3), 0, 0, 3);
      }
    } },
  { name: 'crackle', w: (e) => 0.4, boom: 1.0, crackleSound: true,
    fn(sh) {
      burstSphere(sh, 270, 680, { col: [1, 0.62, 0.2], life: [1.3, 2.0], sizePt: [1.8, 2.5], bri: [3.0, 4.6], drag: 2.9, grav: 1.0, crackle: 1, cool: 3 });
    } },
  { name: 'salute', w: (e) => e > 0.55 ? 0.5 : 0.04, boom: 1.55,
    fn(sh) {
      fireball(sh, 1.7);
      burstSphere(sh, 30, 850, { col: [1, 0.95, 0.85], life: [0.25, 0.4], sizePt: [1.6, 2.2], bri: [5, 8], drag: 2.2, grav: 0.8, cool: 0.5 });
      shake = Math.max(shake, 5 * sh.size);
    } },
  { name: 'ghost', w: (e) => 0.6, boom: 1.0,
    fn(sh) {
      // whole sphere re-ignites in a second color mid-flight
      burstSphere(sh, 320, 720, { col: sh.col, col2: sh.col2, swap: rr(0.5, 0.85), life: [1.6, 2.2], sizePt: [1.9, 2.7], bri: [3.4, 5.2], drag: 2.9, grav: 0.95, cool: 9 });
    } },
  { name: 'kamuro', w: () => 0, boom: 1.35, crackleSound: true,
    fn(sh) {
      // golden brocade crown: huge, dense, hangs for seconds
      burstSphere(sh, 420, 820, { col: [1, 0.74, 0.32], life: [4.5, 6.5], sizePt: [1.8, 2.5], bri: [2.6, 3.8], drag: 1.5, grav: 1.15, emit: rr(12, 16), tlife: 1.3, shimmer: 0.45, cool: 2 });
      burstSphere(sh, 90, 300, { col: [1, 0.9, 0.7], life: [1.0, 1.6], sizePt: [1.8, 2.4], bri: [4, 6], drag: 3.0, grav: 0.9, cool: 1 });
      shake = Math.max(shake, 4);
    } },
  { name: 'aquatic', w: () => 0, boom: 1.15,
    fn(sh) {
      // detonates ON the water: hemisphere dome + skimmers racing the surface
      sh.y = Math.max(sh.y, 4);
      const n = Math.round(300 * sh.size * spawnScale());
      const d = [0, 0, 0];
      for (let i = 0; i < n; i++) {
        sphereDir(d); d[1] = Math.abs(d[1]);
        const v = 620 * sh.size * (0.82 + 0.18 * R());
        const c = jit(sh.col);
        pspawn(sh.x, 4, sh.z, d[0] * v, d[1] * v, d[2] * v,
          rr(1.4, 2.0), c[0], c[1], c[2], rr(1.9, 2.7), rr(3.4, 5.2),
          2.9, 0.95, R() < 0.25 ? 2 : 0, rr(15, 30), 0, 0, 0, 0, rr(4, 7));
      }
      const m = Math.round(22 * sh.size * spawnScale());
      for (let i = 0; i < m; i++) {
        const th = R() * TAU;
        pspawn(sh.x, 5, sh.z,
          Math.cos(th) * rr(300, 560), rr(15, 60), Math.sin(th) * rr(100, 240),
          rr(0.8, 1.3), 1, 0.75, 0.35, 2.2, rr(2.5, 4), 1.6, 0.45, 0, 0, 30, 0.4, 0, 0, 5);
      }
      splashSpray(sh.x, sh.z, 1.6);
    } },
  { name: 'yonshaku', w: () => 0, boom: 1.5, crackleSound: true,
    fn(sh) {
      // the 48-inch monster: triple-layer break that owns the whole sky
      burstSphere(sh, 700, 900, { col: [1, 0.72, 0.30], life: [2.8, 4.2], sizePt: [2.0, 2.9], bri: [3.2, 4.8], drag: 2.6, grav: 1.0, emit: rr(6, 9), tlife: 0.8, shimmer: 0.3, cool: 2.5 });
      burstSphere(sh, 220, 560, { col: sh.col, life: [2.0, 3.0], sizePt: [1.9, 2.6], bri: [3.6, 5.2], drag: 2.8, grav: 0.95, cool: 8 });
      burstSphere(sh, 120, 240, { col: [0.95, 0.97, 1], life: [3.0, 4.5], sizePt: [1.8, 2.4], bri: [4, 6], drag: 2.6, grav: 0.4, mode: 1, cool: 99 });
      shake = Math.max(shake, 9);
    } },
];
const KAMURO = EFFECTS.findIndex((f) => f.name === 'kamuro');
const AQUA = EFFECTS.findIndex((f) => f.name === 'aquatic');
const YON = EFFECTS.findIndex((f) => f.name === 'yonshaku');

// ---------------------------------------------------------------- shells
const shells = [];
let shake = 0;

function launchShell(opts) {
  // opts: tx, ty (world apex), z, effIdx, size — fired from the nearest barge
  let barge = BARGES[0], bd = 1e9;
  for (const b of BARGES) {
    const dd = Math.abs(b.x - opts.tx);
    if (dd < bd) { bd = dd; barge = b; }
  }
  if (R() < 0.25) barge = pick(BARGES); // crews trade shots across the water
  const px0 = barge.x + rr(-25, 25);
  const bz = barge.z + rr(-15, 15);
  const s = FOV / (FOV + bz);
  const ty = Math.max(120, opts.ty);
  const vy = Math.sqrt(2 * G * ty) * 1.04;
  const T = vy / G;
  const sh = {
    x: px0, y: 0, z: bz,
    vx: (opts.tx - px0) / T, vy, vz: (opts.z - bz) / T,
    t: 0, fuse: opts.aquatic ? (2 * vy / G) * rr(0.95, 0.985)
              : T * (opts.rocket ? rr(0.80, 0.92) : rr(0.90, 0.97)),
    effIdx: opts.effIdx, size: opts.size,
    rocket: !!opts.rocket,
    spinF: rr(7, 13), spinP: R() * TAU, spinA: rr(2200, 4200),
    breaks: opts.rocket ? 0 : (R() < 0.22 ? (R() < 0.25 ? 2 : 1) : 0),
    col: jit(pick(PALETTES)), col2: jit(pick(PALETTES)),
    pan: clamp((px0 * s) / (cssW * 0.5), -0.9, 0.9)
  };
  shells.push(sh);
  if (sh.rocket) Sound.whistle(0, 'up', sh.pan, Math.min(sh.fuse, 1.7));
  else Sound.launch(0, sh.pan);
  // muzzle flash lights the barge and stirs the water
  addFlash(sh.x, 8, sh.z, 0.6, [1, 0.72, 0.42]);
  pspawn(sh.x, 6, sh.z, 0, 0, 0, 0.09, 1, 0.8, 0.5, 22, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  addSmoke(sh.x, 4, sh.z, 2, 0.6);
  addRipple(sh.x, sh.z, 0.3);
}

function explode(sh) {
  const eff = EFFECTS[sh.effIdx];
  eff.fn(sh);
  fireball(sh, 1);
  const avg = eff.name === 'willow' || eff.name === 'palm' || eff.name === 'horsetail' ? GOLD : sh.col;
  addFlash(sh.x, sh.y, sh.z, (eff.name === 'salute' ? 4.2 : 2.6) * sh.size, avg);
  addSmoke(sh.x, sh.y, sh.z, ri(9, 14), sh.size);
  const s = FOV / (FOV + sh.z);
  const dx = sh.x * s, dy = horizonPx - sh.y * s - cssH * 0.6;
  const dist = Math.sqrt(dx * dx + dy * dy + (sh.z + 420) * (sh.z + 420));
  const delay = dist / 4200 + rr(0, 0.03);
  const far = clamp((dist - 500) / 1500, 0, 1);
  Sound.boom(delay, clamp(eff.boom * sh.size * 0.78, 0.35, 1.4), sh.pan, far);
  if (eff.crackleSound || eff.name === 'palm') Sound.crackle(delay + 0.22, 1.9, 80, sh.pan, far);
  if (eff.name === 'aquatic') Sound.splash(delay, sh.pan);
  if (eff.name === 'yonshaku') {
    // the monster gets a rolling echo off the far shore and a guaranteed ovation
    Sound.boom(delay + rr(0.5, 0.8), 0.9, sh.pan, 0.6);
    Sound.cheer(delay + 0.5, 1.6);
    Sound.cheer(delay + 1.4, 1.2);
    phoneBoost = 4;
  }
  // the crowd reacts to the big ones
  const wow = sh.size * eff.boom;
  if (wow > 1.1 && R() < 0.55) Sound.cheer(delay + rr(0.3, 0.8), clamp(wow - 0.7, 0.3, 1.5));
  if (wow > 0.9) phoneBoost = Math.min(phoneBoost + wow * 0.5, 4);
  // occasional falling screamers tumbling out of the burst — rare, and
  // clearly after the report so they don't blur into the explosion
  if (!sh.rocket && R() < 0.08) {
    const nW = ri(1, 3);
    for (let k = 0; k < nW; k++) Sound.whistle(delay + rr(0.35, 0.9), 'fall', sh.pan + rr(-0.2, 0.2));
    const d2 = [0, 0, 0];
    for (let k = 0; k < nW + 2; k++) {
      sphereDir(d2);
      pspawn(sh.x, sh.y, sh.z,
        d2[0] * rr(80, 200), d2[1] * rr(40, 140) - 40, d2[2] * rr(80, 200),
        rr(1.4, 2.2), 1, 0.75, 0.4, 2.6, 6, 0.6, 0.9, 0, 0, 70, 0.7, 0, 0, 4);
    }
  }
  // double / triple break: a live inner shell thrown from the burst
  if (sh.breaks > 0) {
    const d3 = [0, 0, 0]; sphereDir(d3);
    shells.push({
      x: sh.x, y: sh.y, z: sh.z,
      vx: sh.vx * 0.4 + d3[0] * rr(40, 120),
      vy: sh.vy * 0.3 + rr(-20, 70),
      vz: sh.vz * 0.4 + d3[2] * rr(40, 120),
      t: 0, fuse: rr(0.45, 0.8),
      effIdx: pick([0, 5, 6, 8, 10]),   // peony / crossette / strobe / crackle / ghost
      size: sh.size * rr(0.55, 0.75),
      rocket: false, spinF: 0, spinP: 0, spinA: 0,
      breaks: sh.breaks - 1,
      col: jit(pick(PALETTES)), col2: jit(pick(PALETTES)),
      pan: sh.pan
    });
  }
  if (eff.boom > 1.3) shake = Math.max(shake, 4.5 * sh.size);
  else if (sh.size > 1.15) shake = Math.max(shake, 2.2);
}

function updateShells(dt) {
  for (let i = shells.length - 1; i >= 0; i--) {
    const sh = shells[i];
    sh.t += dt;
    sh.vy -= G * dt;
    const dr = Math.exp(-0.06 * dt);
    sh.vx *= dr; sh.vy *= dr;
    sh.vx += rr(-30, 30) * dt; // slight wobble
    if (sh.rocket) {
      // corkscrew flight path
      sh.vx += Math.sin(sh.t * sh.spinF + sh.spinP) * sh.spinA * dt;
      sh.vz += Math.cos(sh.t * sh.spinF + sh.spinP) * sh.spinA * 0.6 * dt;
    }
    sh.x += sh.vx * dt; sh.y += sh.vy * dt; sh.z += sh.vz * dt;
    if (sh.t >= sh.fuse) { explode(sh); shells.splice(i, 1); continue; }
    // comet head + sparks (rockets burn hotter and shed more)
    if (sh.rocket)
      pspawn(sh.x, sh.y, sh.z, sh.vx, sh.vy, sh.vz, 0.05, 1, 0.78, 0.45, 2.4, 10, 0, 1, 0, 0, 0, 0, 0, 0, 0);
    else
      pspawn(sh.x, sh.y, sh.z, sh.vx, sh.vy, sh.vz, 0.05, 1, 0.85, 0.6, 3.0, 8, 0, 1, 0, 0, 0, 0, 0, 0, 0);
    if (R() < dt * (sh.rocket ? 170 : 70)) {
      pspawn(sh.x + rr(-2, 2), sh.y + rr(-2, 2), sh.z + rr(-2, 2),
        sh.vx * 0.1 + rr(-14, 14), sh.vy * 0.1 + rr(-30, 0), sh.vz * 0.1 + rr(-14, 14),
        rr(0.25, 0.7), 1, 0.6, 0.25, 1.6, sh.rocket ? 2.2 : 1.2, 3, 0.4, R() < 0.4 ? 2 : 0, rr(25, 45), 0, 0, 0, 0, 99);
    }
    // smoke shed along the flight path; rockets smoke harder than mortars
    sh.smokeAcc = (sh.smokeAcc || 0) + dt * (sh.rocket ? 45 : 22);
    while (sh.smokeAcc >= 1) {
      sh.smokeAcc -= 1;
      trailSmoke(sh.x, sh.y, sh.z, sh.vx, sh.vy, sh.vz, sh.rocket ? 1.0 : 1.35);
    }
  }
}

// ---------------------------------------------------------------- ground effects
function fireMine() {
  const b = pick(BARGES);
  const x = b.x + rr(-20, 20), z = b.z + rr(-10, 10);
  const s = FOV / (FOV + z);
  const pan = clamp((x * s) / (cssW * 0.5), -0.9, 0.9);
  const col = jit(pick(PALETTES));
  const n = Math.round(rr(40, 70) * spawnScale());
  for (let i = 0; i < n; i++) {
    const ang = rr(-0.6, 0.6);
    const v = rr(380, 820);
    const c = jit(col);
    pspawn(x + rr(-6, 6), 4, z + rr(-6, 6),
      Math.sin(ang) * v * 0.55 + rr(-30, 30), Math.cos(ang) * v, rr(-40, 40),
      rr(0.9, 1.7), c[0], c[1], c[2], rr(1.6, 2.4), rr(2.5, 4), 1.5, 1.0,
      R() < 0.3 ? 2 : 0, rr(18, 36), 0, 0, 0, 0, 7);
  }
  addFlash(x, 30, z, 1.2, col);
  addSmoke(x, 10, z, 3, 0.8);
  addRipple(x, z, 0.5);
  Sound.boom(0.02, 0.55, pan, 0);
  shake = Math.max(shake, 1.5);
}

const groundFx = [];
function startGroundFx(type) {
  const b = pick(BARGES);
  const z = b.z + rr(-20, 20);
  const x = b.x + rr(-35, 35);
  const s = FOV / (FOV + z);
  const fx = {
    type, x, z, t: 0, acc: 0, next: 0,
    dur: type === 'fountain' ? rr(6, 11) : rr(4, 7),
    pan: clamp((x * s) / (cssW * 0.5), -0.9, 0.9),
    col: R() < 0.6 ? GOLD : jit(pick(PALETTES))
  };
  groundFx.push(fx);
  if (type === 'fountain') Sound.fountain(fx.dur, fx.pan);
}
function updateGroundFx(dt) {
  for (let i = groundFx.length - 1; i >= 0; i--) {
    const f = groundFx[i];
    f.t += dt;
    if (f.t >= f.dur) { groundFx.splice(i, 1); continue; }
    if (f.type === 'fountain') {
      // cone of sparks from the waterline, ramping in and out
      const env = Math.min(1, f.t / 1.2) * Math.min(1, (f.dur - f.t) / 1.5);
      f.acc += 240 * env * spawnScale() * dt;
      while (f.acc >= 1) {
        f.acc -= 1;
        const ang = rr(-0.30, 0.30);
        const v = rr(170, 340) * (0.6 + 0.4 * env);
        const c = jit(f.col);
        pspawn(f.x + rr(-4, 4), 2, f.z + rr(-4, 4),
          Math.sin(ang) * v * 0.5 + rr(-14, 14), Math.cos(ang) * v, rr(-22, 22),
          rr(0.6, 1.5), c[0], c[1], c[2], rr(1.2, 2.0), rr(1.4, 2.6),
          1.1, 1.0, R() < 0.5 ? 2 : 0, rr(20, 40), 0, 0, 0, 0, 99);
      }
    } else {
      // roman candle: a comet ball every few tenths of a second
      if (f.t >= f.next) {
        f.next = f.t + rr(0.35, 0.6);
        const c = jit(f.col);
        pspawn(f.x, 2, f.z, rr(-25, 25), rr(430, 580), rr(-20, 20),
          rr(1.0, 1.4), c[0], c[1], c[2], 3.0, 6, 0.9, 1.0, 0, 0, 35, 0.5, 0, 0, 6);
        Sound.candlePop(f.pan);
      }
    }
  }
}

// ---------------------------------------------------------------- water ripples
const ripples = [];
const rippleArr = new Float32Array(8 * 4);
function addRipple(wx, wz, amp) {
  if (ripples.length >= 8) ripples.shift();
  const s = FOV / (FOV + wz);
  ripples.push({
    u: (cssW * 0.5 + wx * s) / cssW,
    // splashes live just below their reflection: nearer shells sit lower
    v: (1 - HORIZON) - lerp(0.10, 0.015, clamp(wz / 650, 0, 1)),
    amp, age: 0
  });
}
function updateRipples(dt) {
  for (let i = ripples.length - 1; i >= 0; i--) {
    ripples[i].age += dt;
    if (ripples[i].age > 4.5) ripples.splice(i, 1);
  }
  rippleArr.fill(0);
  for (let i = 0; i < Math.min(8, ripples.length); i++) {
    const r = ripples[i];
    rippleArr[i * 4] = r.u;
    rippleArr[i * 4 + 1] = r.v;
    rippleArr[i * 4 + 2] = r.amp * Math.exp(-r.age * 0.7);
    rippleArr[i * 4 + 3] = r.age;
  }
}

// ---------------------------------------------------------------- dragon
let dragon = null;
function splashSpray(x, z, mul) {
  const n = Math.round(50 * mul * spawnScale());
  for (let i = 0; i < n; i++) {
    pspawn(x + rr(-30, 30), rr(0, 10), z + rr(-20, 20),
      rr(-120, 120), rr(120, 520) * mul, rr(-80, 80),
      rr(0.35, 0.8), 0.55, 0.75, 0.95, rr(1.3, 2.0), rr(1.2, 2.4),
      1.6, 2.2, 0, 0, 0, 0, 0, 0, 99);
  }
  addFlash(x, 20, z, 0.5, [0.4, 0.6, 0.9]);
  addRipple(x, z, mul * 0.8);
}
function summonDragon() {
  if (dragon) return;
  const z = rr(120, 320);
  dragon = {
    t: 0, dur: rr(10, 13), phase: 0, // 0 eruption, 1 swooping flight, 2 dive
    x: rr(-0.30, 0.30) * cssW, y: -40, z,
    vx: rr(-60, 60), vy: rr(620, 760), vz: 0,
    cruiseVx: (R() < 0.5 ? 1 : -1) * rr(130, 230),
    yTop: rr(380, 520),
    seed: R() * 100, nextBreath: rr(1.0, 1.8), breathUntil: -1,
    pan: 0, acc: 0, maneAcc: 0, fireAcc: 0,
    col: pick([[1, 0.62, 0.18], [0.95, 0.25, 0.12], [0.35, 1, 0.4]]) // gold, red, jade
  };
  splashSpray(dragon.x, dragon.z, 1.2);
  Sound.splash(0, clamp((dragon.x * (FOV / (FOV + z))) / (cssW * 0.5), -0.9, 0.9));
  Sound.roar(0.15, 1);
}
function updateDragon(dt) {
  if (!dragon) return;
  const d = dragon;
  d.t += dt;
  // steering forces by phase
  let ax = 0, ay = 0;
  if (d.phase === 0) {
    // eruption: rockets out of the water, wiggling as it climbs
    ay = -160;
    ax = Math.sin(d.t * 5 + d.seed) * 160;
    if (d.y >= d.yTop * 0.85 || d.vy < 200) d.phase = 1;
  } else if (d.phase === 1) {
    // swooping flight: damped spring to altitude + oscillating forcing = dives and climbs
    ax = (d.cruiseVx - d.vx) * 1.2 + Math.sin(d.t * 0.8 + d.seed) * 140;
    ay = (d.yTop - d.y) * 2.0 - d.vy * 1.3 + Math.sin(d.t * 1.7 + d.seed * 2) * 620;
    const lim = (cssW / (FOV / (FOV + d.z))) * 0.46;
    if (d.x > lim) d.cruiseVx = -Math.abs(d.cruiseVx);
    if (d.x < -lim) d.cruiseVx = Math.abs(d.cruiseVx);
    if (d.t >= d.dur - 1.6) d.phase = 2;
  } else {
    ay = -1300; // final dive into the water
  }
  d.vx += ax * dt; d.vy += ay * dt;
  d.vz = Math.sin(d.t * 0.5 + d.seed) * 40;
  d.x += d.vx * dt; d.y += d.vy * dt; d.z += d.vz * dt;
  if (d.phase === 2 && d.y <= -30) {
    splashSpray(d.x, d.z, 1.4);
    Sound.splash(0, d.pan);
    dragon = null;
    return;
  }
  if (d.t >= d.dur + 2) { dragon = null; return; }

  const hx = d.x, hy = d.y, hz = d.z, vx = d.vx, vy = d.vy;
  const s = FOV / (FOV + hz);
  d.pan = clamp((hx * s) / (cssW * 0.5), -0.9, 0.9);
  const sp = Math.hypot(vx, vy) || 1;
  const bx = vx / sp, by = vy / sp; // direction of motion
  // blazing head
  pspawn(hx, hy, hz, vx, vy, 0, 0.06, 1, 0.85, 0.55, 5.5, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  // body: bright spine ribbon inside an ember aura
  d.acc += 320 * spawnScale() * dt;
  while (d.acc >= 1) {
    d.acc -= 1;
    const c = jit(d.col);
    const spine = R() < 0.4;
    const j = spine ? 4 : 16;
    pspawn(hx + rr(-j, j), hy + rr(-j, j), hz + rr(-j, j),
      vx * 0.06 + rr(-12, 12), vy * 0.06 + rr(-4, 18), rr(-12, 12),
      spine ? rr(1.1, 1.6) : rr(0.6, 1.2),
      c[0], c[1], c[2],
      spine ? rr(2.0, 2.7) : rr(1.3, 1.9),
      spine ? rr(3.2, 4.4) : rr(1.2, 2.2),
      3.0, 0.06,
      R() < 0.5 ? 2 : 0, rr(18, 36), 0, 0, 0, 0, 99);
  }
  // mane streaming back along the flight path
  d.maneAcc += 26 * spawnScale() * dt;
  while (d.maneAcc >= 1) {
    d.maneAcc -= 1;
    pspawn(hx, hy + 4, hz,
      -bx * rr(60, 160) + rr(-20, 20), -by * rr(60, 160) + rr(40, 110), rr(-20, 20),
      rr(0.4, 0.8), 1, 0.8, 0.4, 1.6, rr(1.5, 2.6), 2.2, 0.15, 2, rr(25, 45), 0, 0, 0, 0, 99);
  }
  // fire breath, exhaled in the direction it is flying
  if (d.t >= d.nextBreath) {
    d.nextBreath = d.t + rr(2.2, 3.4);
    d.breathUntil = d.t + 0.55;
    addFlash(hx, hy, hz, 1.4, [1, 0.5, 0.15]);
    Sound.breathFx(0, d.pan);
    if (R() < 0.4) Sound.roar(0, 0.55);
  }
  if (d.t < d.breathUntil) {
    d.fireAcc += 220 * spawnScale() * dt;
    while (d.fireAcc >= 1) {
      d.fireAcc -= 1;
      const fv = rr(220, 460);
      pspawn(hx + bx * 14, hy + by * 14, hz,
        bx * fv + rr(-40, 40), by * fv + rr(-40, 40), rr(-50, 50),
        rr(0.4, 0.9), 1, rr(0.3, 0.55), 0.08, rr(1.6, 2.4), rr(2.5, 4.5),
        1.8, 0.5, 0, 0, 0, 0, 0, 0, 5);
    }
  }
}

// ---------------------------------------------------------------- audio
const Sound = {
  ctx: null, enabled: false, userMuted: false,
  master: null, send: null, echoIn: null, noise: null, satCurve: null,
  init() {
    if (this.ctx) return;
    const C = window.AudioContext || window.webkitAudioContext;
    if (!C) return;
    const ctx = this.ctx = new C();

    // master chain: warm low shelf, tamed highs, gentle glue compression
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -10; comp.knee.value = 30; comp.ratio.value = 4;
    comp.attack.value = 0.003; comp.release.value = 0.35;
    const body = ctx.createBiquadFilter();
    body.type = 'lowshelf'; body.frequency.value = 120; body.gain.value = 3.5;
    const soften = ctx.createBiquadFilter();
    soften.type = 'highshelf'; soften.frequency.value = 7000; soften.gain.value = -4;
    this.master = ctx.createGain(); this.master.gain.value = 0.8;
    this.master.connect(body); body.connect(soften); soften.connect(comp);
    comp.connect(ctx.destination);

    const len = ctx.sampleRate * 3;
    this.noise = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = this.noise.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;

    // tanh curve: saturates the sub so small speakers still hear the boom
    const curve = new Float32Array(257);
    for (let i = 0; i < 257; i++) curve[i] = Math.tanh(2.4 * (i / 128 - 1));
    this.satCurve = curve;

    // reverb impulse: early slapbacks + a tail that darkens as it decays
    const rl = Math.floor(ctx.sampleRate * 3.2);
    const ir = ctx.createBuffer(2, rl, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const e = ir.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < rl; i++) {
        const t = i / rl;
        lp += ((Math.random() * 2 - 1) - lp) * (0.04 + 0.42 * (1 - t));
        e[i] = lp * Math.pow(1 - t, 2.0);
      }
      for (let k = 0; k < 6; k++) {
        const at = Math.floor(rr(0.02, 0.09) * ctx.sampleRate);
        if (at < rl) e[at] += rr(0.2, 0.5) * (R() < 0.5 ? -1 : 1);
      }
    }
    const conv = ctx.createConvolver(); conv.buffer = ir;
    const wet = ctx.createGain(); wet.gain.value = 0.5;
    conv.connect(wet); wet.connect(this.master);
    this.send = conv;

    // dark feedback delay: the report slapping back off the buildings
    const din = ctx.createGain();
    const dly = ctx.createDelay(1.0); dly.delayTime.value = 0.27;
    const dlp = ctx.createBiquadFilter(); dlp.type = 'lowpass'; dlp.frequency.value = 900;
    const fb = ctx.createGain(); fb.gain.value = 0.38;
    const dout = ctx.createGain(); dout.gain.value = 0.4;
    din.connect(dly); dly.connect(dlp); dlp.connect(fb); fb.connect(dly);
    dlp.connect(dout); dout.connect(this.master);
    this.echoIn = din;

    // pre-render explosion + crackle samples (much punchier than live filters)
    this.booms = [];
    for (let i = 0; i < 4; i++) this.booms.push(this.renderBoom());
    this.crackles = [];
    for (let i = 0; i < 2; i++) this.crackles.push(this.renderCrackle());
    this.whistles = { up: [], fall: [] };
    for (let i = 0; i < 2; i++) {
      this.whistles.up.push(this.renderWhistle('up'));
      this.whistles.fall.push(this.renderWhistle('fall'));
    }
    // decode the real recordings; until they arrive (or if they fail),
    // the synth buffers above keep working as the fallback
    this.samples = {
      booms: [], bigBooms: [], smallPops: [],
      multi: null, volley: null, crackle: null, whistleUp: null
    };
    if (window.SFX_B64) {
      const S = this.samples;
      // find the bang transient so playback starts ON the explosion,
      // not on the recording's silent/whoosh lead-in
      const onsetOf = (buf) => {
        const dd = buf.getChannelData(0);
        let peak = 0;
        for (let i = 0; i < dd.length; i++) { const a = Math.abs(dd[i]); if (a > peak) peak = a; }
        const th = peak * 0.5;
        for (let i = 0; i < dd.length; i++)
          if (Math.abs(dd[i]) >= th) return Math.max(0, i / buf.sampleRate - 0.012);
        return 0;
      };
      const dec = (b64, cb) => {
        if (!b64) return;
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        ctx.decodeAudioData(bytes.buffer, cb, () => {});
      };
      const bang = (list) => (b) => list.push({ b, on: onsetOf(b) });
      dec(SFX_B64.boom1, bang(S.booms));
      dec(SFX_B64.boom2, bang(S.booms));
      // note: SFX_B64.pop (rockets-exploding) is unused for booms — it has
      // whistles baked into the recording, which read as wrong on bursts
      dec(SFX_B64.big1, bang(S.bigBooms));
      dec(SFX_B64.big2, bang(S.bigBooms));
      dec(SFX_B64.big3, bang(S.bigBooms));
      dec(SFX_B64.multi, (b) => { S.multi = b; });
      dec(SFX_B64.volley, (b) => { S.volley = b; });
      dec(SFX_B64.crackle, (b) => { S.crackle = b; });
      dec(SFX_B64.whistleUp, (b) => { S.whistleUp = b; });
    }
  },
  // sample-accurate boom built like a real shell report:
  // N-wave shock transient → resonant swept-filter body ("whoomp") →
  // pitch-drop bloom → sub sweep → wobbling rumble, then water/shore
  // slap echoes, soft-clipped together
  renderBoom() {
    const sr = this.ctx.sampleRate, dur = 3.2, n = (sr * dur) | 0;
    const buf = this.ctx.createBuffer(1, n, sr);
    const d = buf.getChannelData(0);
    const subF0 = rr(60, 85), subDrop = rr(1.8, 2.8);
    const bloomF0 = rr(220, 320), bloomDrop = rr(6, 9);
    const w1 = rr(7, 11), w2 = rr(19, 27), pw1 = R() * 6, pw2 = R() * 6;
    const kA = 1 - Math.exp(-TAU * 3500 / sr);
    const kB = 1 - Math.exp(-TAU * 250 / sr);
    let ph = 0, ph2 = 0, bp = 0, lo = 0, rumLp = 0, lpA = 0, lpB = 0;
    const qDamp = 0.55;
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const nz = Math.random() * 2 - 1;
      // shock front: 3ms N-wave pressure spike (+ peak swinging to -)
      const nwave = t < 0.003 ? (1 - t / 0.0015) * 1.5 : 0;
      // crack: bright broadband burst with real presence (~80ms)
      const crack = nz * Math.exp(-t * 45) * 1.5;
      // roar wash: broadband 250–3500Hz band, the explosion "air"
      lpA += kA * (nz - lpA);
      lpB += kB * (nz - lpB);
      const wash = (lpA - lpB) * Math.exp(-t * 3.2) * 1.6;
      // resonant swept filter — the decaying-pitch "whoomp" character
      const fc = 60 + 2800 * Math.exp(-t * 7.5);
      const f = 2 * Math.sin(Math.PI * fc / sr);
      const x = nz * Math.exp(-t * 2.6);
      lo += f * bp;
      const hi = x - lo - qDamp * bp;
      bp += f * hi;
      const body = lo * 2.0;
      // pitch-drop bloom
      const fb = 45 + (bloomF0 - 45) * Math.exp(-t * bloomDrop);
      ph2 += TAU * fb / sr;
      const bloom = Math.sin(ph2) * Math.exp(-t * 5.0) * 0.7;
      // sub sweep
      const fs = 28 + (subF0 - 28) * Math.exp(-t * subDrop);
      ph += TAU * fs / sr;
      const sub = Math.sin(ph) * Math.exp(-t * 1.7) * 0.85;
      // rolling rumble
      rumLp += (1 - Math.exp(-TAU * 100 / sr)) * ((Math.random() * 2 - 1) - rumLp);
      const rum = rumLp * Math.exp(-t * 0.95)
        * (0.75 + 0.25 * Math.sin(t * w1 + pw1) + 0.15 * Math.sin(t * w2 + pw2));
      d[i] = nwave + crack + wash + body + bloom + sub + rum * 0.7;
    }
    // early slap echoes off the water and far shore, darkened
    const e1 = (rr(0.07, 0.12) * sr) | 0, e2 = (rr(0.19, 0.27) * sr) | 0;
    const src2 = d.slice();
    const k = 1 - Math.exp(-TAU * 700 / sr);
    let el1 = 0, el2 = 0;
    for (let i = 0; i < n; i++) {
      el1 += k * ((i >= e1 ? src2[i - e1] : 0) - el1);
      el2 += k * ((i >= e2 ? src2[i - e2] : 0) - el2);
      d[i] = src2[i] + el1 * 0.32 + el2 * 0.16;
    }
    for (let i = 0; i < n; i++) d[i] = Math.tanh(d[i] * 0.9) * 0.95 * (1 - i / n);
    return buf;
  },
  // pyro whistle: a resonant tube scream — harsh harmonic stack + breath
  // noise tracking the pitch, fast irregular flutter, warble. No clean glide.
  renderWhistle(kind) {
    const sr = this.ctx.sampleRate;
    const dur = kind === 'up' ? 1.7 : 1.9;
    const n = (sr * dur) | 0;
    const buf = this.ctx.createBuffer(1, n, sr);
    const d = buf.getChannelData(0);
    const f0 = kind === 'up' ? rr(1350, 1650) : rr(2500, 3100);
    const warbleHz = kind === 'up' ? 15 : rr(22, 30);
    const warbleAmt = kind === 'up' ? 0.015 : 0.06;
    const warblePh = R() * TAU;
    let ph = 0, bp = 0, lo = 0, fWalk = 0, aWalk = 0;
    for (let i = 0; i < n; i++) {
      const t = i / sr, u = t / dur;
      if ((i & 127) === 0) {
        fWalk = fWalk * 0.9 + (Math.random() - 0.5) * 0.3;
        aWalk = aWalk * 0.85 + (Math.random() - 0.5) * 0.6;
      }
      let f = kind === 'up' ? f0 * (1 + 0.5 * u) : f0 * Math.pow(0.33, u);
      f *= (1 + fWalk * 0.035) * (1 + warbleAmt * Math.sin(TAU * warbleHz * t + warblePh));
      ph += TAU * f / sr;
      const tone = Math.sin(ph) + 0.5 * Math.sin(2 * ph)
                 + 0.28 * Math.sin(3 * ph) + 0.14 * Math.sin(4 * ph);
      // breath: noise through a resonant bandpass riding the pitch
      const fS = 2 * Math.sin(Math.PI * Math.min(f, sr * 0.4) / sr);
      lo += fS * bp;
      const hi = (Math.random() * 2 - 1) - lo - 0.35 * bp;
      bp += fS * hi;
      const flutter = clamp(0.78 + 0.22 * aWalk, 0.45, 1);
      const env = Math.min(1, t / 0.07) * Math.min(1, (1 - u) / 0.18);
      d[i] = Math.tanh((tone * 0.62 + bp * 1.1) * env * flutter * 1.2) * 0.8;
    }
    return buf;
  },
  // bed of popping granules: each pop is a bright decaying ping + noise,
  // density and brightness tapering off — like real crackle microstars
  renderCrackle() {
    const sr = this.ctx.sampleRate, dur = 2.4, n = (sr * dur) | 0;
    const buf = this.ctx.createBuffer(1, n, sr);
    const d = buf.getChannelData(0);
    for (let e = 0; e < 380; e++) {
      const at = Math.floor(Math.pow(R(), 1.6) * n * 0.94);
      const amp = rr(0.12, 1.0) * (1 - (at / n) * 0.55);
      const deep = R() < 0.12;
      const fq = deep ? rr(450, 950) : rr(1800, 9000);
      const tau = (deep ? rr(0.004, 0.009) : rr(0.001, 0.005)) * sr;
      const len = Math.min((tau * 7) | 0, n - at);
      const phr = R() * TAU;
      for (let k = 0; k < len; k++) {
        d[at + k] += (Math.sin(phr + TAU * fq * k / sr) * 0.6
                    + (Math.random() * 2 - 1) * 0.4) * amp * Math.exp(-k / tau);
      }
    }
    for (let i = 0; i < n; i++) d[i] = Math.tanh(d[i] * 1.2) * 0.8;
    return buf;
  },
  route(node, pan, rev, echo) {
    const ctx = this.ctx;
    let tail = node;
    if (ctx.createStereoPanner) {
      const p = ctx.createStereoPanner();
      p.pan.value = clamp(pan || 0, -1, 1);
      node.connect(p); tail = p;
    }
    tail.connect(this.master);
    if (rev) { const g = ctx.createGain(); g.gain.value = rev; tail.connect(g); g.connect(this.send); }
    if (echo) { const g = ctx.createGain(); g.gain.value = echo; tail.connect(g); g.connect(this.echoIn); }
  },
  src(t, dur) {
    const s = this.ctx.createBufferSource();
    s.buffer = this.noise; s.loop = true;
    s.start(t, rr(0, 2));
    s.stop(t + dur);
    return s;
  },
  enable() {
    this.init();
    if (!this.ctx) return;
    this.ctx.resume();
    this.enabled = true;
    this.startAmbience();
    if (this.ambG) this.ambG.gain.value = 1;
    soundBtn.textContent = 'sound · on';
  },
  disable() {
    this.enabled = false;
    if (this.ambG) this.ambG.gain.value = 0;
    soundBtn.textContent = 'sound · off';
  },
  // distant crowd murmur, slowly breathing
  startAmbience() {
    if (this.ambG || !this.ctx) return;
    const ctx = this.ctx;
    this.ambG = ctx.createGain(); this.ambG.gain.value = 1;
    this.ambG.connect(this.master);
    const s = ctx.createBufferSource(); s.buffer = this.noise; s.loop = true;
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 380;
    const g = ctx.createGain(); g.gain.value = 0.011;
    const lfo = ctx.createOscillator(); lfo.frequency.value = 0.11;
    const lg = ctx.createGain(); lg.gain.value = 0.0045;
    lfo.connect(lg); lg.connect(g.gain);
    s.connect(f); f.connect(g); g.connect(this.ambG);
    s.start(); lfo.start();
  },
  // crowd "ooooh" — noise through two vowel formants
  cheer(when, intensity) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime + when;
    const dur = rr(1.6, 2.8);
    const s = this.src(t, dur + 0.3);
    const f1 = ctx.createBiquadFilter(); f1.type = 'bandpass';
    f1.frequency.value = rr(550, 750); f1.Q.value = 2.0;
    const f2 = ctx.createBiquadFilter(); f2.type = 'bandpass';
    f2.frequency.value = rr(950, 1250); f2.Q.value = 2.4;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.035 * Math.min(intensity, 1.6), t + 0.4);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    s.connect(f1); f1.connect(g);
    s.connect(f2); f2.connect(g);
    this.route(g, rr(-0.15, 0.15), 0.5, 0);
  },
  // dragon roar: detuned saws + breath noise through a sweeping growl filter
  roar(when, intensity) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime + when;
    const dur = rr(1.8, 2.6);
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.Q.value = 4;
    f.frequency.setValueAtTime(220, t);
    f.frequency.exponentialRampToValueAtTime(720, t + 0.4);
    f.frequency.exponentialRampToValueAtTime(160, t + dur);
    const g = ctx.createGain();
    const pk = 0.15 * intensity;
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(pk, t + 0.22);
    g.gain.setValueAtTime(pk, t + dur * 0.55);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    const lfo = ctx.createOscillator(); lfo.frequency.value = rr(8, 11);
    const lg = ctx.createGain(); lg.gain.value = pk * 0.35;
    lfo.connect(lg); lg.connect(g.gain);
    lfo.start(t); lfo.stop(t + dur + 0.1);
    for (let k = 0; k < 3; k++) {
      const o = ctx.createOscillator(); o.type = 'sawtooth';
      const fr = rr(52, 64) * (k === 0 ? 1 : k === 1 ? 1.5 : 2.02);
      o.frequency.setValueAtTime(fr, t);
      o.frequency.exponentialRampToValueAtTime(fr * 0.72, t + dur);
      const og = ctx.createGain(); og.gain.value = 0.3;
      o.connect(og); og.connect(f);
      o.start(t); o.stop(t + dur + 0.1);
    }
    const s = this.src(t, dur);
    const nf = ctx.createBiquadFilter(); nf.type = 'lowpass'; nf.frequency.value = 480;
    const ng = ctx.createGain(); ng.gain.value = 0.5;
    s.connect(nf); nf.connect(ng); ng.connect(f);
    f.connect(g);
    this.route(g, 0, 0.55, 0.3);
  },
  splash(when, pan) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime + when;
    const s = this.src(t, 1.2);
    const f = ctx.createBiquadFilter(); f.type = 'lowpass';
    f.frequency.setValueAtTime(2400, t);
    f.frequency.exponentialRampToValueAtTime(500, t + 0.7);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.22, t + 0.025);
    g.gain.exponentialRampToValueAtTime(0.001, t + 1.0);
    s.connect(f); f.connect(g);
    this.route(g, pan, 0.5, 0.2);
  },
  breathFx(when, pan) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime + when;
    const s = this.src(t, 1.0);
    const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.Q.value = 0.8;
    f.frequency.setValueAtTime(1600, t);
    f.frequency.exponentialRampToValueAtTime(350, t + 0.8);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.16, t + 0.10);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.9);
    s.connect(f); f.connect(g);
    this.route(g, pan, 0.4, 0.2);
  },
  launch(when, pan) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime + when;
    // mortar thump
    const o = ctx.createOscillator(); o.type = 'triangle';
    o.frequency.setValueAtTime(150, t);
    o.frequency.exponentialRampToValueAtTime(62, t + 0.22);
    const og = ctx.createGain();
    og.gain.setValueAtTime(0, t);
    og.gain.linearRampToValueAtTime(0.2, t + 0.012);
    og.gain.exponentialRampToValueAtTime(0.001, t + 0.3);
    o.connect(og); o.start(t); o.stop(t + 0.4);
    this.route(og, pan, 0.25, 0);
    // lift hiss trailing the shell upward
    const s = this.src(t, 1.4);
    const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.Q.value = 0.9;
    f.frequency.setValueAtTime(3200, t);
    f.frequency.exponentialRampToValueAtTime(700, t + 1.1);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.04, t + 0.15);
    g.gain.setValueAtTime(0.04, t + 0.55);
    g.gain.exponentialRampToValueAtTime(0.001, t + 1.25);
    s.connect(f); f.connect(g);
    this.route(g, pan, 0.3, 0);
  },
  boom(when, size, pan, far) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime + when;
    far = far || 0;
    // route by shell size: standard bangs (pitched up when small) → heavy blasts
    const SM = this.samples;
    let bank = null, gBase = 0.5 + 0.8 * size;
    if (size > 1.02 && SM.bigBooms.length) { bank = SM.bigBooms; gBase = 0.5 + 0.45 * size; }
    else if (SM.booms.length) bank = SM.booms;
    const real = !!bank;
    const entry = real ? pick(bank) : null;
    const s = ctx.createBufferSource();
    s.buffer = real ? entry.b : pick(this.booms);
    // bigger shells play slower → deeper, longer
    s.playbackRate.value = (real ? (1.22 - 0.34 * Math.min(size, 1.4)) : (1.18 - 0.38 * Math.min(size, 1.4))) * rr(0.94, 1.06);
    const lp = ctx.createBiquadFilter(); lp.type = 'lowpass';
    lp.frequency.value = lerp(16000, 1300, far);
    const g = ctx.createGain();
    g.gain.value = (real ? gBase : (0.25 + 0.65 * size)) * (1 - far * 0.45);
    s.connect(lp); lp.connect(g);
    s.start(t, real ? entry.on : 0);
    this.route(g, pan, 0.35 + 0.35 * far, 0.5 * (1 - far));
    if (real) {
      // synth sub layer under the recording for physical weight
      const o = ctx.createOscillator(); o.type = 'sine';
      o.frequency.setValueAtTime(64 + 26 * size, t);
      o.frequency.exponentialRampToValueAtTime(28, t + 0.55 + 0.4 * size);
      const og = ctx.createGain();
      og.gain.setValueAtTime(0, t);
      og.gain.linearRampToValueAtTime(0.4 * size * (1 - far * 0.5), t + 0.02);
      og.gain.exponentialRampToValueAtTime(0.001, t + 0.9 + 0.7 * size);
      o.connect(og); o.start(t); o.stop(t + 2);
      this.route(og, pan * 0.5, 0.25, 0);
    }
  },
  crackle(when, dur, n, pan, far) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime + when;
    const att = 1 - (far || 0) * 0.5;
    // real crackle recording: random slice, sped up to firework density
    if (this.samples.crackle) {
      const s = ctx.createBufferSource();
      s.buffer = this.samples.crackle;
      const rate = rr(1.35, 1.7);
      const play = Math.min(dur || 1.9, 2.6);
      s.playbackRate.value = rate;
      const off = rr(0, Math.max(0, s.buffer.duration - play * rate - 0.1));
      const lp = ctx.createBiquadFilter(); lp.type = 'lowpass';
      lp.frequency.value = lerp(9000, 2500, far || 0);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0, t);
      g.gain.linearRampToValueAtTime(0.55 * att, t + 0.06);
      g.gain.setValueAtTime(0.55 * att, t + play * 0.55);
      g.gain.exponentialRampToValueAtTime(0.001, t + play);
      s.connect(lp); lp.connect(g);
      s.start(t, off, play + 0.2);
      this.route(g, pan, 0.4, 0.15);
    }
    // synth granule bed underneath (or alone as fallback)
    const s2 = ctx.createBufferSource();
    s2.buffer = pick(this.crackles);
    s2.playbackRate.value = rr(0.9, 1.1);
    const lp2 = ctx.createBiquadFilter(); lp2.type = 'lowpass';
    lp2.frequency.value = lerp(12000, 2500, far || 0);
    const g2 = ctx.createGain();
    g2.gain.value = (this.samples.crackle ? 0.18 : 0.5) * att;
    s2.connect(lp2); lp2.connect(g2);
    s2.start(t);
    this.route(g2, pan, 0.4, 0.15);
  },
  // ambient barrage texture for finales and rocket volleys
  barrage(kind, pan) {
    if (!this.enabled) return;
    const b = kind === 'volley' ? this.samples.volley : this.samples.multi;
    if (!b) return;
    const ctx = this.ctx, t = ctx.currentTime;
    const s = ctx.createBufferSource();
    s.buffer = b;
    s.playbackRate.value = rr(0.92, 1.08);
    const lp = ctx.createBiquadFilter(); lp.type = 'lowpass';
    lp.frequency.value = 2400;
    const g = ctx.createGain();
    g.gain.value = kind === 'volley' ? 0.22 : 0.3;
    s.connect(lp); lp.connect(g);
    s.start(t);
    this.route(g, pan, 0.6, 0.2);
  },
  // pyrotechnic whistle: 'up' = screaming rocket ascent, 'fall' = descending screamer
  whistle(when, kind, pan, dur) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime + when;
    const real = kind === 'up' && this.samples.whistleUp;
    const s = ctx.createBufferSource();
    s.buffer = real ? this.samples.whistleUp : pick(this.whistles[kind]);
    const want = dur || (kind === 'up' ? rr(1.2, 1.7) : rr(1.3, 1.9));
    s.playbackRate.value = clamp(s.buffer.duration / want, 0.8, 1.35) * rr(0.96, 1.05);
    const g = ctx.createGain();
    g.gain.value = real ? rr(0.3, 0.4) : rr(0.055, 0.075);
    s.connect(g);
    s.start(t);
    this.route(g, pan, 0.45, 0.2);
  },
  fountain(dur, pan) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime;
    const s = this.src(t, dur + 0.3);
    const f = ctx.createBiquadFilter(); f.type = 'bandpass';
    f.frequency.value = rr(2300, 3300); f.Q.value = 0.8;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.045, t + 1.0);
    g.gain.setValueAtTime(0.045, t + Math.max(1.2, dur - 1.2));
    g.gain.linearRampToValueAtTime(0.0001, t + dur);
    s.connect(f); f.connect(g);
    this.route(g, pan, 0.35, 0);
  },
  candlePop(pan) {
    if (!this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime;
    const o = ctx.createOscillator(); o.type = 'triangle';
    o.frequency.setValueAtTime(210, t);
    o.frequency.exponentialRampToValueAtTime(85, t + 0.12);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.12, t + 0.008);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.18);
    o.connect(g); o.start(t); o.stop(t + 0.25);
    this.route(g, pan, 0.2, 0);
  }
};

// ---------------------------------------------------------------- show
const show = {
  nextAt: 0.8, manualFinaleUntil: -1, scale: CALM ? 0.45 : 1,
  queue: [], lastKamuro: -40, lastDragon: -40, lastYon: -220, lastAquatic: -40,
  energy(t) {
    if (t < this.manualFinaleUntil) return 1.0;
    const tt = t % 118;
    let e;
    if (tt < 12) e = 0.22 + (tt / 12) * 0.18;
    else if (tt < 58) e = 0.42 + 0.16 * Math.sin(tt * 0.23);
    else if (tt < 88) e = 0.62;
    else if (tt < 101) e = 1.0;
    else if (tt < 109) e = 0.06;
    else e = 0.3;
    return e * this.scale;
  },
  pickEffect(e) {
    let total = 0;
    for (const f of EFFECTS) total += f.w(e);
    let r = R() * total;
    for (let i = 0; i < EFFECTS.length; i++) {
      r -= EFFECTS[i].w(e);
      if (r <= 0) return i;
    }
    return 0;
  },
  randomTarget() {
    const z = rr(60, 650);
    const s = FOV / (FOV + z);
    const sx = cssW * rr(0.14, 0.86);
    const sy = cssH * rr(0.15, 0.50);
    return { tx: (sx - cssW * 0.5) / s, ty: (horizonPx - sy) / s, z };
  },
  launchRandom(e) {
    const tgt = this.randomTarget();
    launchShell({
      tx: tgt.tx, ty: tgt.ty, z: tgt.z,
      effIdx: this.pickEffect(e),
      size: rr(0.7, 1.05) + e * 0.35
    });
  },
  launchRockets(t, count) {
    if (count >= 3) Sound.barrage('volley', rr(-0.3, 0.3));
    for (let i = 0; i < count; i++) {
      const tgt = this.randomTarget();
      this.queue.push({
        at: t + i * rr(0.25, 0.55),
        opts: {
          tx: tgt.tx, ty: tgt.ty * rr(0.6, 0.9), z: tgt.z,
          effIdx: pick([0, 5, 8]),       // small peony / crossette / crackle pop
          size: rr(0.42, 0.6), rocket: true
        }
      });
    }
  },
  update(t) {
    for (let i = this.queue.length - 1; i >= 0; i--) {
      if (t >= this.queue[i].at) { launchShell(this.queue[i].opts); this.queue.splice(i, 1); }
    }
    if (t < this.nextAt) return;
    const e = this.energy(t);
    if (e < 0.04) {
      // the dragon owns the dark lull after the finale
      if (!dragon && t - this.lastDragon > 100 && (t % 118) > 100) {
        this.lastDragon = t;
        summonDragon();
      }
      this.nextAt = t + 0.5; return;
    }
    // once per cycle: the golden kamuro gets the sky to itself
    const tt = t % 118;
    if (t - this.lastKamuro > 95 && tt > 76 && tt < 90) {
      this.lastKamuro = t;
      const z = rr(200, 340);
      const s = FOV / (FOV + z);
      launchShell({
        tx: rr(-0.12, 0.12) * cssW, ty: (horizonPx - cssH * 0.16) / s, z,
        effIdx: KAMURO, size: rr(1.6, 1.9)
      });
      this.nextAt = t + 5.0;
      return;
    }
    // every few cycles: the yonshakudama, fired far and high, sky to itself
    if (t - this.lastYon > 280 && tt > 58 && tt < 70) {
      this.lastYon = t;
      const z = rr(350, 500);
      const s = FOV / (FOV + z);
      launchShell({
        tx: rr(-0.08, 0.08) * cssW, ty: (horizonPx - cssH * 0.06) / s, z,
        effIdx: YON, size: 1.6
      });
      this.nextAt = t + 7.5;
      return;
    }
    // rare aquatic shell lobbed onto the open water
    if (t - this.lastAquatic > 45 && e > 0.3 && e < 0.9 && R() < 0.08) {
      this.lastAquatic = t;
      launchShell({
        tx: rr(-0.3, 0.3) * cssW, ty: rr(160, 240), z: rr(60, 200),
        effIdx: AQUA, size: rr(1.0, 1.3), aquatic: true
      });
      this.nextAt = t + 2.2;
      return;
    }
    // mines off the barge decks; frequent during finales
    if (e > 0.4 && R() < (e > 0.85 ? 0.35 : 0.10)) fireMine();
    // ground effects between shells: fountains and roman candles
    if (groundFx.length < 3 && e > 0.3 && R() < 0.3)
      startGroundFx(R() < 0.6 ? 'fountain' : 'candle');
    // every so often: a volley of screaming rockets instead of a shell
    if (R() < 0.25 && e > 0.2) {
      this.launchRockets(t, ri(2, 4));
      this.nextAt = t + rr(1.2, 2.2);
      return;
    }
    const n = e > 0.85 ? 1 + ((R() * 2.6) | 0) : (R() < e * 0.35 ? 2 : 1);
    for (let i = 0; i < n; i++) this.launchRandom(e);
    // distant simultaneous shells thicken the finale soundscape
    if (e > 0.85 && R() < 0.3) Sound.barrage('multi', rr(-0.5, 0.5));
    const base = lerp(3.6, 0.16, Math.pow(Math.min(e, 1), 1.6));
    this.nextAt = t + base * rr(0.65, 1.4);
  }
};

// ---------------------------------------------------------------- input
let firstGesture = true;
function dismissIntro() { introEl.classList.add('gone'); }
setTimeout(dismissIntro, 7000);

canvas.addEventListener('pointerdown', (ev) => {
  if (firstGesture) {
    firstGesture = false;
    dismissIntro();
    if (!Sound.userMuted) Sound.enable();
  }
  const z = rr(80, 420);
  const s = FOV / (FOV + z);
  const tx = (ev.clientX - cssW * 0.5) / s;
  const ty = Math.max(140, (horizonPx - ev.clientY) / s);
  launchShell({ tx, ty, z, effIdx: show.pickEffect(0.6), size: rr(0.85, 1.3) });
});

soundBtn.addEventListener('click', (ev) => {
  ev.stopPropagation();
  if (Sound.enabled) { Sound.disable(); Sound.userMuted = true; }
  else { Sound.userMuted = false; Sound.enable(); }
});

window.addEventListener('keydown', (ev) => {
  if (ev.key === 's' || ev.key === 'S') soundBtn.click();
  else if (ev.key === 'f' || ev.key === 'F') show.manualFinaleUntil = nowS + 7;
  else if (ev.key === 'r' || ev.key === 'R') show.launchRockets(nowS, ri(2, 4));
  else if (ev.key === 'd' || ev.key === 'D') summonDragon();
  else if (ev.key === 'a' || ev.key === 'A') {
    launchShell({
      tx: rr(-0.3, 0.3) * cssW, ty: rr(160, 240), z: rr(60, 200),
      effIdx: AQUA, size: rr(1.0, 1.3), aquatic: true
    });
  } else if (ev.key === 'y' || ev.key === 'Y') {
    const z = rr(350, 500); const s = FOV / (FOV + z);
    launchShell({
      tx: rr(-0.08, 0.08) * cssW, ty: (horizonPx - cssH * 0.06) / s, z,
      effIdx: YON, size: 1.6
    });
  }
  else {
    const d = parseInt(ev.key, 10);
    if (d >= 1 && d <= EFFECTS.length) {
      const tgt = show.randomTarget();
      launchShell({ tx: tgt.tx, ty: tgt.ty, z: tgt.z, effIdx: d - 1, size: rr(0.9, 1.25) });
    }
  }
});

// ---------------------------------------------------------------- resize
function resize() {
  cssW = window.innerWidth; cssH = window.innerHeight;
  horizonPx = cssH * HORIZON;
  devW = Math.max(2, Math.round(cssW * dprQ));
  devH = Math.max(2, Math.round(cssH * dprQ));
  canvas.width = devW; canvas.height = devH;
  buildBarges();
  buildTargets();
  buildSkyline();
  buildCrowd();
}
window.addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- render
let nowS = 0, prevT = performance.now() / 1000;
let frameAvg = 16;
let lastQualityChange = 0;

function render() {
  const tn = performance.now() / 1000;
  let dt = tn - prevT;
  prevT = tn;
  const frameMs = dt * 1000;
  frameAvg += (frameMs - frameAvg) * 0.05;
  dt = clamp(dt, 0.0001, 1 / 30);
  nowS += dt;
  const t = nowS;

  // auto quality
  if (tn - lastQualityChange > 3) {
    if (frameAvg > 21 && dprQ > 0.8) { dprQ = Math.max(0.8, dprQ - 0.25); lastQualityChange = tn; resize(); }
    else if (frameAvg < 11 && dprQ < Math.min(window.devicePixelRatio || 1, 1.75)) {
      dprQ = Math.min(window.devicePixelRatio || 1, 1.75, dprQ + 0.25); lastQualityChange = tn; resize();
    }
  }

  wind = 12 + 8 * Math.sin(t * 0.07);
  show.update(t);
  updateShells(dt);
  updateGroundFx(dt);
  updateDragon(dt);
  updateFlashes(dt);
  updatePhones(dt);
  updateRipples(dt);
  const pCount = updateParticles(dt, t);
  const sCount = updateSmoke(dt);
  shake *= Math.exp(-dt * 5);

  // 1 — decay previous trails into trailB
  target(trailB);
  gl.disable(gl.BLEND);
  gl.useProgram(progDecay.p);
  bindT(trailA, 0);
  gl.uniform1f(progDecay.u.uDecay, Math.exp(-dt / 0.085));
  gl.uniform1f(progDecay.u.uSub, 0.0007 * HDR);
  drawQuad();

  // 2 — splat particles, additive
  if (pCount > 0) {
    gl.bindBuffer(gl.ARRAY_BUFFER, particleVBO);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, vboData.subarray(0, pCount * 6));
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(progPoint.p);
    gl.bindVertexArray(particleVAO);
    gl.drawArrays(gl.POINTS, 0, pCount);
    gl.bindVertexArray(null);
  }
  const tmp = trailA; trailA = trailB; trailB = tmp;

  // 3 — bloom chain
  gl.disable(gl.BLEND);
  target(bloom[0].a);
  gl.useProgram(progBright.p);
  bindT(trailA, 0);
  gl.uniform2f(progBright.u.uTexel, 1 / trailA.w, 1 / trailA.h);
  gl.uniform1f(progBright.u.uThresh, 0.85 * HDR);
  gl.uniform1f(progBright.u.uKnee, 0.5 * HDR);
  drawQuad();
  for (let i = 1; i < BLOOM_LEVELS; i++) {
    target(bloom[i].a);
    gl.useProgram(progDown.p);
    bindT(bloom[i - 1].a, 0);
    gl.uniform2f(progDown.u.uTexel, 1 / bloom[i - 1].a.w, 1 / bloom[i - 1].a.h);
    drawQuad();
  }
  gl.useProgram(progBlur.p);
  for (let i = 0; i < BLOOM_LEVELS; i++) {
    target(bloom[i].b);
    bindT(bloom[i].a, 0);
    gl.uniform2f(progBlur.u.uDir, 1 / bloom[i].a.w, 0);
    drawQuad();
    target(bloom[i].a);
    bindT(bloom[i].b, 0);
    gl.uniform2f(progBlur.u.uDir, 0, 1 / bloom[i].a.h);
    drawQuad();
  }

  // 4 — composite sky + skyline
  target(sceneT);
  gl.useProgram(progComp.p);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, skyTex);
  gl.uniform1f(progComp.u.uTime, t);
  gl.uniform1f(progComp.u.uHorizon, 1 - HORIZON);
  gl.uniform1f(progComp.u.uAspect, cssW / cssH);
  gl.uniform1f(progComp.u.uHdr, HDR);
  gl.uniform2f(progComp.u.uRes, devW, devH);
  gl.uniform4fv(progComp.u['uFlash[0]'], flashPosArr);
  gl.uniform3fv(progComp.u['uFlashCol[0]'], flashColArr);
  drawQuad();

  // smoke, premultiplied over
  if (sCount > 0) {
    gl.bindBuffer(gl.ARRAY_BUFFER, smokeInst);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, smokeData.subarray(0, sCount * 10));
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(progSmoke.p);
    gl.uniform2f(progSmoke.u.uViewport, devW, devH);
    gl.uniform1f(progSmoke.u.uTime, t);
    gl.bindVertexArray(smokeVAO);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, sCount);
    gl.bindVertexArray(null);
  }

  // trails + bloom, additive
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE);
  gl.useProgram(progAdd.p);
  bindT(trailA, 0);
  for (let i = 0; i < BLOOM_LEVELS; i++) bindT(bloom[i].a, i + 1);
  gl.uniform1f(progAdd.u.uBloom, 0.55);
  drawQuad();

  // 5 — final: water, tonemap, grade, crowd
  target(null);
  gl.disable(gl.BLEND);
  gl.useProgram(progFinal.p);
  bindT(sceneT, 0);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, crowdTex);
  let flashAmb = 0;
  for (const f of flashes) flashAmb += f.i;
  gl.uniform1f(progFinal.u.uFlashAmb, Math.min(flashAmb, 3));
  gl.uniform3fv(progFinal.u['uPhone[0]'], phoneArr);
  gl.uniform4fv(progFinal.u['uRipple[0]'], rippleArr);
  gl.uniform1f(progFinal.u.uTime, t);
  gl.uniform1f(progFinal.u.uHorizon, 1 - HORIZON);
  gl.uniform1f(progFinal.u.uExposure, 1.12 / HDR);
  gl.uniform2f(progFinal.u.uShake,
    (R() * 2 - 1) * shake / cssW, (R() * 2 - 1) * shake / cssH);
  gl.uniform2f(progFinal.u.uRes, devW, devH);
  drawQuad();

  requestAnimationFrame(render);
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) prevT = performance.now() / 1000;
});

// opening volley
setTimeout(() => { if (show.nextAt < 1) show.launchRandom(0.4); }, 600);
requestAnimationFrame(render);

})();
