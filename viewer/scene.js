// Stillwater, live. Lighting = baked lamplight + baked sky visibility x a live sky + a live sun.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

// uniforms shared by every material
export const U = {
  uTime: { value: 0 }, uDay: { value: 0 }, uDusk: { value: 1 }, uNight: { value: 0 },
  uLamp: { value: 1 }, uSun: { value: new THREE.Vector3(0, 1, 0) }, uSunCol: { value: new THREE.Color() },
};

const NOISE = /* glsl */`
float h31(vec3 p){ p=fract(p*.1031); p+=dot(p,p.zyx+31.32); return fract((p.x+p.y)*p.z); }
float n3(vec3 p){ vec3 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(mix(h31(i),h31(i+vec3(1,0,0)),f.x),mix(h31(i+vec3(0,1,0)),h31(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(h31(i+vec3(0,0,1)),h31(i+vec3(1,0,1)),f.x),mix(h31(i+vec3(0,1,1)),h31(i+vec3(1,1,1)),f.x),f.y),f.z); }
float fbm(vec3 p){ float s=0.,a=.5; for(int i=0;i<4;i++){ s+=a*n3(p); p=p*2.03+7.1; a*=.5; } return s/.9375; }
`;

// The sky, the haze and every reflection use this one function. d is a three.js direction (y up).
const SKY = /* glsl */`
uniform float uTime,uDay,uDusk,uNight,uLamp; uniform vec3 uSun,uSunCol;
vec3 ramp4(float q,vec3 a,vec3 b,vec3 c,vec3 d,float p,float r){
  return q<p?mix(a,b,q/p):q<r?mix(b,c,(q-p)/(r-p)):mix(c,d,(q-r)/(1.-r)); }
vec3 skyCol(vec3 d,bool detail){
  d=normalize(d); float e=max(d.y,0.),q=pow(e,.55);
  vec3 day=ramp4(q,vec3(.74,.82,.93),vec3(.52,.68,.92),vec3(.25,.43,.78),vec3(.10,.22,.56),.25,.55);
  vec3 dsk=ramp4(q,vec3(.330,.330,.445),vec3(.225,.272,.438),vec3(.108,.172,.345),vec3(.036,.066,.160),.22,.50);
  vec3 ngt=ramp4(q,vec3(.040,.052,.092),vec3(.022,.034,.074),vec3(.010,.018,.046),vec3(.005,.010,.028),.25,.55);
  vec3 c=day*uDay+dsk*uDusk+ngt*uNight;
  vec3 g=normalize(vec3(-.60,0.,-.80)); float a=max(dot(d,g),0.);
  float glow=pow(a,3.)*exp(-6.5*e)*.85*(uDusk+uNight*.10);
  c=mix(c,vec3(.93,.47,.29),clamp(glow,0.,1.));
  c+=vec3(1.5,.62,.20)*pow(a,26.)*exp(-12.*e)*uDusk;
  float s=max(dot(d,uSun),0.);
  c+=uSunCol*(pow(s,12.)*.05+pow(s,300.)*.25);
  if(detail){
    vec2 pv=d.xz/(e+.16);
    float w=fbm(vec3(pv.x*.5+pv.y*.25,pv.y*1.6-pv.x*.8,3.)*1.2),w2=n3(vec3(pv*.45,9.));
    float cl=smoothstep(.50,.80,w)*smoothstep(.35,.65,w2)*smoothstep(.015,.14,e);
    vec3 lit=mix(vec3(.30,.31,.43),vec3(1.12,.52,.40),pow(a,1.5)*exp(-2.*e))*uDusk+vec3(1.08)*uDay+vec3(.05,.06,.09)*uNight;
    c=mix(c,lit,cl*.7);
    vec3 sp=d*330.; vec3 id=floor(sp); float h=h31(id);
    float st=smoothstep(.9975,1.,h)*smoothstep(.42,.05,length(fract(sp)-.5));
    c+=vec3(.85,.9,1.)*st*3.*smoothstep(.02,.25,e)*clamp(uNight*1.1+uDusk*.04,0.,1.)*(1.-cl);
  }
  return c; }
vec3 haze(vec3 col,vec3 wp,vec3 cam){
  vec3 v=wp-cam; float far=max(length(v)-105.,0.);
  float lo=exp(-max(wp.y,0.)/48.);
  float k=mix(1.6e-4+1.05e-3*lo,1.2e-4+2.6e-4*lo,uDay);
  float f=.97*(1.-exp(-far*k));
  return mix(col,skyCol(vec3(v.x,.012*length(v),v.z),false)*.96,f); }
`;

const DETAIL = {
  limestone: `float m=fbm(vWP*1.9); float b=fbm(vWP*.35+4.); diffuseColor.rgb*=mix(vec3(1.),vec3(.80,.74,.66),smoothstep(.50,.76,m)*.42)*(.95+.12*b);
    float vn=abs(fbm(vWP*.9+11.)-.5); diffuseColor.rgb*=1.-.13*(1.-smoothstep(0.,.02,vn));
    float jw=max(fwidth(vUv.x),.001); float j=abs(fract(vUv.x*2.+.5)-.5); diffuseColor.rgb*=1.-.42*(1.-smoothstep(.003,.003+jw*2.5,j))*clamp(.006/jw,0.,1.);
    float wet=1.-smoothstep(.02,.32,vWP.y+(m-.5)*.3); diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.125,.12,.08),wet*.75);`,
  pale: `float m=fbm(vWP*2.1); diffuseColor.rgb*=mix(vec3(1.),vec3(.84,.79,.72),smoothstep(.48,.76,m)*.4)*(.96+.08*n3(vWP*17.));
    float wet=1.-smoothstep(.0,.12,vWP.y); diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.10,.10,.075),wet*.8);`,
  floor: `float u=vUv.x,v=vUv.y*.62; float ta=abs(fract(u+v)-.5),tb=abs(fract(u-v)-.5); float m=fbm(vWP*1.6);
    vec3 lt=mix(vec3(.66,.60,.51),vec3(.55,.47,.385),smoothstep(.35,.7,m)); vec3 dk=mix(vec3(.10,.12,.107),vec3(.21,.23,.20),smoothstep(.42,.62,fbm(vWP*3.+5.)));
    float ln=ta*ta+tb*tb,fw=fwidth(ln); diffuseColor.rgb=mix(dk,lt,smoothstep(.090-fw,.092+fw,ln));
    float ed=max(ta,tb),fe=fwidth(ed); float br=smoothstep(.489-fe,.4905+fe,ed)*clamp(.012/fe,0.,1.); diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.62,.40,.18),br);`,
  deck: `float b=vUv.x/.16,id=floor(b),fr=abs(fract(b)-.5),fw=fwidth(b); float r=h31(vec3(id,3.,1.));
    float g=fbm(vec3(vUv.x*22.,vUv.y*1.3+r*40.,r*9.)); diffuseColor.rgb=mix(vec3(.12,.082,.054),vec3(.235,.175,.125),g)*(.8+.4*r);
    diffuseColor.rgb*=1.-.85*smoothstep(.46-fw,.48,fr)*clamp(.25/fw,0.,1.);`,
  timber: `float g=fbm(vWP*vec3(7.,7.,7.)+fbm(vWP*2.)*3.); diffuseColor.rgb*=.62+.75*g;`,
  moss: `float g=fbm(vWP*2.4),f=n3(vWP*34.); diffuseColor.rgb=mix(vec3(.040,.085,.018),vec3(.125,.175,.035),g)*(.7+.6*f);`,
  soil: `diffuseColor.rgb*=.6+.8*fbm(vWP*4.);`, bark: `diffuseColor.rgb*=.5+.9*fbm(vWP*vec3(9.,2.4,9.));`,
  bronze: `diffuseColor.rgb*=.75+.5*fbm(vWP*3.);`, gold: `diffuseColor.rgb*=.8+.35*fbm(vWP*6.);`,
};

function lit(src) {
  const name = src.name.replace(/^web_/, '');
  const m = new THREE.MeshStandardMaterial({ color: src.color, roughness: src.roughness, metalness: src.metalness, vertexColors: src.vertexColors, name });
  if (!/limestone|pale|gold|books/.test(name)) m.side = THREE.DoubleSide;   // thin or open surfaces
  m.envMapIntensity = 1; m.defines = { ...m.defines, USE_UV: '' };
  m.onBeforeCompile = s => {
    Object.assign(s.uniforms, U);
    s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>
      attribute vec4 _glow; attribute vec4 _sky; varying vec3 vGlow,vVis,vWP;`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
      vGlow=_glow.rgb*_glow.rgb*16.; vVis=_sky.rgb*_sky.rgb; vec4 wq=vec4(transformed,1.);
      #ifdef USE_INSTANCING
        wq=instanceMatrix*wq;
      #endif
      vWP=(modelMatrix*wq).xyz;`);
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
      varying vec3 vGlow,vVis,vWP; ${NOISE}${SKY}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
      { ${DETAIL[name] || ''} }`)
      .replace('#include <opaque_fragment>', `#include <opaque_fragment>
      if(any(isnan(gl_FragColor.rgb)))gl_FragColor.rgb=vec3(0.); gl_FragColor.rgb=clamp(gl_FragColor.rgb,0.,40.);`)
      .replace('#include <aomap_fragment>', `
      vec3 vis=clamp(vVis,0.,1.4),lamp=clamp(vGlow,0.,16.)*uLamp;
      reflectedLight.indirectDiffuse*=vis;
      reflectedLight.indirectSpecular*=vis*vis;
      reflectedLight.indirectDiffuse+=material.diffuseColor*lamp;
      reflectedLight.indirectSpecular+=material.specularColor*lamp*${name === 'gold' ? '1.5' : name === 'bronze' ? '.9' : '.5'};
      ${/leaf|grass/.test(name) ? 'reflectedLight.indirectDiffuse+=diffuseColor.rgb*uSunCol*.10*vis;' : ''}`);
  };
  m.customProgramCacheKey = () => 'lit_' + name;
  return m;
}

const VARY = `attribute vec4 _glow; attribute vec4 _sky; varying vec3 vGlow,vVis,vWP,vN;
  void main(){ vec4 p=vec4(position,1.); vec3 n=normal;
  #ifdef USE_INSTANCING
    p=instanceMatrix*p; n=mat3(instanceMatrix)*n;
  #endif
  p=modelMatrix*p; vWP=p.xyz; vN=normalize(mat3(modelMatrix)*n); vGlow=_glow.rgb*_glow.rgb*16.; vVis=_sky.rgb*_sky.rgb; gl_Position=projectionMatrix*viewMatrix*p; }`;

const pane = () => new THREE.ShaderMaterial({ name: 'pane', uniforms: U, transparent: true, side: THREE.DoubleSide, depthWrite: false, vertexShader: VARY,
  fragmentShader: `varying vec3 vGlow,vVis,vWP,vN; ${NOISE}${SKY}
  void main(){ vec3 V=normalize(vWP-cameraPosition),N=normalize(vN); bool back=dot(V,N)>0.; if(back)N=-N;
    float q=fbm(vWP*1.6+3.); vec3 c=mix(vec3(1.,.80,.52),vec3(.96,.60,.28),smoothstep(.3,.72,q));
    float f=.04+.96*pow(clamp(1.-abs(dot(V,N)),0.,1.),5.); vec3 lamp=clamp(vGlow,0.,16.)*uLamp;
    vec3 o; float a;
    if(back){ vec3 sk=skyCol(vec3(V.x,abs(V.y)*.6+.12,V.z),false); o=c*(sk*.62+uSunCol*.05*max(dot(uSun,V),0.))+c*lamp*.10; a=.50+.25*q; }
    else { o=c*lamp*1.15+c*.10*skyCol(N,false); a=.60+.2*q; vec3 R=reflect(V,N); o+=f*skyCol(R,true)*vec3(1.); a=mix(a,1.,f); }
    gl_FragColor=vec4(clamp(o,0.,40.),clamp(a,0.,1.)); }` });

const glowMat = (name, k) => { const m = new THREE.ShaderMaterial({ name, uniforms: { ...U, k: { value: k } }, vertexShader: VARY,
  fragmentShader: `uniform float k,uLamp; void main(){ gl_FragColor=vec4(vec3(1.,.58,.25)*k*(.12+.88*uLamp),1.); }` }); return m; };

// ------------------------------------------------------------------ the lake
function lake(res) {
  const geo = new THREE.CircleGeometry(5000, 96);
  const water = new Reflector(geo, { textureWidth: res[0], textureHeight: res[1], clipBias: .002, multisample: 0, shader: {
    name: 'Lake', uniforms: { tDiffuse: { value: null }, textureMatrix: { value: null }, color: { value: null } },
    vertexShader: `uniform mat4 textureMatrix; varying vec4 vR; varying vec3 vWP; void main(){ vR=textureMatrix*vec4(position,1.); vWP=(modelMatrix*vec4(position,1.)).xyz; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `uniform sampler2D tDiffuse; varying vec4 vR; varying vec3 vWP; ${NOISE}${SKY}
    float hgt(vec2 p){ float t=uTime*.22; return .70*n3(vec3(p*vec2(.55,1.25)+vec2(t*.5,t*.2),t*.5))+.22*n3(vec3(p*vec2(1.7,3.1)-vec2(t*.6,0.),t))+.03*n3(vec3(p*5.3,t*2.)); }
    void main(){ vec3 V=vWP-cameraPosition; float D=length(V); V/=D;
      float br=smoothstep(.42,.70,n3(vec3(vWP.xz*.022,uTime*.01))); float e=.06; vec2 p=vWP.xz;
      float h=hgt(p),amp=(.0022+.011*br)*exp(-D/170.);
      vec2 g=vec2(hgt(p+vec2(e,0.))-h,hgt(p+vec2(0.,e))-h)/e*amp;
      vec3 N=normalize(vec3(-g.x,1.,-g.y));
      vec4 q=vR; q.xy+=vec2(g.x*.55,g.y*1.5)*q.w*1.1; vec3 R=clamp(texture2DProj(tDiffuse,q).rgb,0.,40.);
      float c=max(dot(-V,N),0.); float F=.02+.98*pow(clamp(1.-c,0.,1.),5.);
      vec3 deep=vec3(.006,.020,.024)*(skyCol(vec3(0.,1.,0.),false)*4.+.06)+vec3(.0015,.003,.004);
      vec3 o=mix(deep,R,F); gl_FragColor=vec4(haze(o,vWP,cameraPosition),1.); }` } });
  Object.assign(water.material.uniforms, U);
  water.rotation.x = -Math.PI / 2; water.name = 'Lake';
  return water;
}

const poolMat = lakeMat => new THREE.ShaderMaterial({ name: 'pool', uniforms: { tDiffuse: lakeMat.uniforms.tDiffuse, textureMatrix: lakeMat.uniforms.textureMatrix, ...U },
  vertexShader: `uniform mat4 textureMatrix; varying vec4 vR; varying vec3 vWP; void main(){ vec4 w=modelMatrix*vec4(position,1.); vWP=w.xyz; vR=textureMatrix*vec4(w.x,-w.z,w.y,1.); gl_Position=projectionMatrix*viewMatrix*w; }`,
  fragmentShader: `uniform sampler2D tDiffuse; uniform float uTime; varying vec4 vR; varying vec3 vWP; ${NOISE}
  void main(){ vec3 V=normalize(vWP-cameraPosition); vec4 q=vR; q.x+=(n3(vec3(vWP.xz*1.6,uTime*.25))-.5)*.010*q.w; float F=.05+.95*pow(clamp(1.-abs(V.y),0.,1.),5.);
  gl_FragColor=vec4(texture2DProj(tDiffuse,q).rgb*max(F,.16)+vec3(.003,.006,.006),1.); }` });

// ------------------------------------------------------------------ the valley
function valley(d) {
  const G = new THREE.Group(), { nr, nt, terrain: v, trees } = d, n = nr * nt, P = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { P[i * 3] = v[i * 3]; P[i * 3 + 1] = v[i * 3 + 2]; P[i * 3 + 2] = -v[i * 3 + 1]; }
  const I = []; for (let a = 0; a < nt; a++) for (let b = 0; b < nr - 1; b++) { const c = (a + 1) % nt, k = a * nr + b, l = c * nr + b; I.push(k, k + 1, l + 1, k, l + 1, l); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setIndex(I); g.computeVertexNormals();
  if (g.attributes.normal.getY(5) < 0) { for (let i = 0; i < I.length; i += 3) [I[i], I[i + 1]] = [I[i + 1], I[i]]; g.setIndex(I); g.computeVertexNormals(); }
  const vs = tree => `varying vec3 vWP,vN; varying float vH; void main(){ vec4 p=vec4(position,1.); vec3 n=normal; vH=0.;
    ${tree ? 'p=instanceMatrix*p; n=mat3(instanceMatrix)*n; vH=fract(instanceMatrix[3].x*7.13);' : ''} vWP=p.xyz; vN=normalize(n); gl_Position=projectionMatrix*viewMatrix*p; }`;
  const fs = tree => `varying vec3 vWP,vN; varying float vH; ${NOISE}${SKY}
    void main(){ vec3 N=normalize(vN); ${tree ? 'vec3 c=mix(vec3(.013,.028,.017),vec3(.036,.057,.027),vH); if(!gl_FrontFacing)N=-N;' : `
      float a=fbm(vWP*.012),b=fbm(vWP*.05+3.); N=normalize(N+(vec3(n3(vWP*.09),0.,n3(vWP*.09+9.))-.5)*vec3(.7,0.,.7));
      vec3 c=mix(vec3(.040,.058,.022),vec3(.105,.100,.040),a); vec3 rk=mix(vec3(.105,.102,.108),vec3(.235,.222,.212),b);
      float s=max(1.-smoothstep(.60,.86,N.y+(b-.5)*.3),smoothstep(330.,520.,vWP.y+a*260.)); c=mix(c,rk,s);
      c=mix(c,vec3(.80,.82,.86),smoothstep(330.,500.,vWP.y+(b-.5)*150.)*smoothstep(.45,.72,N.y));`}
      vec3 o=c*(skyCol(vec3(N.x,.55+.45*N.y,N.z),false)*(.55+.45*N.y)+uSunCol*max(dot(N,uSun),0.)*.32+vec3(1.,.5,.3)*uDusk*.16*max(dot(N,normalize(vec3(-.6,.25,-.8))),0.));
      gl_FragColor=vec4(haze(o,vWP,cameraPosition),1.); }`;
  const mk = t => new THREE.ShaderMaterial({ uniforms: U, vertexShader: vs(t), fragmentShader: fs(t), side: t ? THREE.DoubleSide : THREE.FrontSide });
  G.add(new THREE.Mesh(g, mk(false)));
  // one spruce, many places
  const tv = [], ti = []; let s = 7; const R = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let t = 0; t < 9; t++) { const q = t / 9, z = .07 + .9 * q, L = .21 * (1 - q) ** .85 + .012, nb = 7 - Math.floor(q * 3), a0 = R() * 6.3;
    for (let b = 0; b < nb; b++) { const a = a0 + b * 6.283 / nb + R() * .3, l = L * (.75 + R() * .4), w = l * .5, c = Math.cos(a), n2 = Math.sin(a), k = tv.length / 3;
      for (const [x, y, h] of [[0, 0, .05], [.6 * l, w, -.24 * l], [l, 0, -.42 * l], [.6 * l, -w, -.24 * l]]) tv.push(x * c - y * n2, z + h, x * n2 + y * c);
      ti.push(k, k + 1, k + 2, k, k + 2, k + 3); } }
  const tg = new THREE.BufferGeometry(); tg.setAttribute('position', new THREE.Float32BufferAttribute(tv, 3)); tg.setIndex(ti); tg.computeVertexNormals();
  const m = trees.length / 4, T = new THREE.InstancedMesh(tg, mk(true), m), M = new THREE.Matrix4(), Q = new THREE.Quaternion(), Y = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < m; i++) { const h = trees[i * 4 + 3]; M.compose(new THREE.Vector3(trees[i * 4], trees[i * 4 + 2], -trees[i * 4 + 1]), Q.setFromAxisAngle(Y, i * 2.4), new THREE.Vector3(h, h, h)); T.setMatrixAt(i, M); }
  T.frustumCulled = false; G.add(T); return G;
}

// ------------------------------------------------------------------ views (three.js axes)
export const VIEWS = {
  shore:    { name: 'From the shore', p: [25, 2.7, 113], t: [0, 13.6, 0], fov: 41, near: 48, far: 190 },
  arrive:   { name: 'Arriving', p: [4.2, 2.1, 47], t: [-.6, 9.2, 8], fov: 62, near: 26, far: 90 },
  cloister: { name: 'The cloister', p: [11.6, 2.0, 29.3], t: [2.5, 2.35, 29.9], fov: 72, near: 1, far: 16 },
  court:    { name: 'The court', p: [5.4, 2.7, 10.2], t: [-.2, 7.6, 0], fov: 84, near: 7, far: 13.5, inside: 1 },
  up:       { name: 'Looking up', p: [1.6, 1.9, 7.6], t: [.3, 11.5, 1.0], fov: 96, near: 4, far: 14, inside: 1 },
  above:    { name: 'From the air', p: [62, 47, 78], t: [0, 8.5, 0], fov: 38, near: 60, far: 210 },
};

// ------------------------------------------------------------------ start
export async function start(canvas, onProgress, base = '') {
  const small = matchMedia('(max-width:760px),(pointer:coarse)').matches;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap; renderer.shadowMap.autoUpdate = false;
  renderer.toneMapping = THREE.AgXToneMapping;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(41, 1, .1, 9000);
  // plain scrolling belongs to the page; pinch or ctrl/cmd + wheel zooms the model
  canvas.addEventListener('wheel', e => { if (!e.ctrlKey && !e.metaKey && !document.fullscreenElement) e.stopImmediatePropagation(); }, { capture: true });
  const ctl = new OrbitControls(camera, canvas);
  Object.assign(ctl, { enableDamping: true, dampingFactor: .06, enablePan: false, rotateSpeed: .45, zoomSpeed: .7, maxPolarAngle: 2.6 });
  canvas.style.touchAction = 'pan-y';

  const sky = new THREE.Mesh(new THREE.SphereGeometry(8000, 48, 24), new THREE.ShaderMaterial({ uniforms: U, side: THREE.BackSide, depthWrite: false,
    vertexShader: `varying vec3 vD; void main(){ vD=position; gl_Position=projectionMatrix*viewMatrix*vec4(position+cameraPosition,1.); }`,
    fragmentShader: `varying vec3 vD; ${NOISE}${SKY} void main(){ gl_FragColor=vec4(skyCol(vD,true),1.); }` }));
  sky.renderOrder = -10; sky.frustumCulled = false; scene.add(sky);
  const envScene = new THREE.Scene(); const es = new THREE.Mesh(new THREE.SphereGeometry(50, 32, 16), new THREE.ShaderMaterial({ uniforms: U, side: THREE.BackSide,
    vertexShader: `varying vec3 vD; void main(){ vD=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `varying vec3 vD; ${NOISE}${SKY} void main(){ vec3 d=normalize(vD); vec3 c=skyCol(vec3(d.x,abs(d.y),d.z),false); gl_FragColor=vec4(d.y<0.?c*.30:c,1.); }` }));
  envScene.add(es); const pmrem = new THREE.PMREMGenerator(renderer); let env;

  const sun = new THREE.DirectionalLight(0xffffff, 1); sun.castShadow = true; sun.shadow.mapSize.setScalar(small ? 2048 : 4096);
  Object.assign(sun.shadow.camera, { left: -44, right: 44, top: 44, bottom: -44, near: 10, far: 260 }); sun.shadow.bias = -.0004; sun.shadow.normalBias = .04; scene.add(sun, sun.target);

  // download with real progress
  const [glb, val] = await Promise.all([bytes(base + 'stillwater.glb', onProgress), fetch(base + 'valley.json').then(r => r.json())]);
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(glb, '');
  scene.add(valley(val));
  const water = lake(small ? [512, 512] : [1024, 1024]); scene.add(water);
  const mats = {}, k = { globe: 9, strip: 3.6, shade: 3.2, post: 7, edge: 1.7 };
  const matFor = src => { const n = src.name.replace(/^web_/, ''); return mats[n + src.vertexColors] ??= n === 'pane' ? pane() : n === 'pool' ? poolMat(water.material) : k[n] ? glowMat(n, k[n]) : lit(src); };
  // identical parts become one instanced draw call
  gltf.scene.updateMatrixWorld(true); const groups = new Map();
  gltf.scene.traverse(o => { if (o.isMesh) { const key = o.geometry.uuid + o.material.uuid; (groups.get(key) ?? groups.set(key, []).get(key)).push(o); } });
  const noReflect = [];
  for (const list of groups.values()) { const o = list[0], n = o.material.name.replace(/^web_/, ''), m = matFor(o.material); let mesh;
    if (list.length > 1 && n !== 'pool') { mesh = new THREE.InstancedMesh(o.geometry, m, list.length); list.forEach((q, i) => mesh.setMatrixAt(i, q.matrixWorld)); mesh.frustumCulled = false; }
    else { mesh = new THREE.Mesh(o.geometry, m); mesh.applyMatrix4(o.matrixWorld); }
    mesh.castShadow = !/pane|bronze|globe|strip|shade|post|edge|pool|flower|grass/.test(n); mesh.receiveShadow = true; if (n === 'pane') mesh.renderOrder = 5;
    if (/pool|paper|flower/.test(n)) noReflect.push(mesh); scene.add(mesh); }

  // reflections are refreshed only when something they show has changed
  const refl = water.onBeforeRender; let dirty = true; const last = new THREE.Matrix4();
  water.onBeforeRender = (r, s, c) => { if (!dirty && last.equals(c.matrixWorld)) return; dirty = false; last.copy(c.matrixWorld);
    noReflect.forEach(m => m.visible = false); const tm = r.toneMapping; r.toneMapping = THREE.NoToneMapping; refl.call(water, r, s, c); r.toneMapping = tm; noReflect.forEach(m => m.visible = true); };
  water.getRenderTarget().texture.type = THREE.HalfFloatType;

  const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: small ? 2 : 4 });
  const comp = new EffectComposer(renderer, rt), bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), .16, .62, 1.9);
  comp.addPass(new RenderPass(scene, camera)); comp.addPass(bloom); comp.addPass(new OutputPass());
  // final grade: the medium-high contrast look of the renders, a little more colour, a soft vignette
  comp.addPass(new ShaderPass({ uniforms: { tDiffuse: { value: null } }, vertexShader: `varying vec2 v; void main(){ v=uv; gl_Position=vec4(position.xy,0.,1.); }`,
    fragmentShader: `uniform sampler2D tDiffuse; varying vec2 v; void main(){ vec3 c=texture2D(tDiffuse,v).rgb; c=mix(c,c*c*(3.-2.*c),.55); c=pow(c,vec3(1.10));
      float l=dot(c,vec3(.2126,.7152,.0722)); c=max(mix(vec3(l),c,1.16),0.); vec2 q=v-.5; c*=1.-.32*dot(q,q)*1.4; gl_FragColor=vec4(c,1.); }` }));

  const S = { t: .55, inside: 0, view: 'shore' };
  const sm = (x, a, b) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };
  function setTime(t) { S.t = t;
    const day = 1 - sm(t, .22, .54), night = sm(t, .62, .98); U.uDay.value = day; U.uNight.value = night; U.uDusk.value = Math.max(0, 1 - day - night);
    const f = Math.min(1, t / .5), az = (-46 - 187 * f) * Math.PI / 180, el = (46 - 49 * f ** 1.15) * Math.PI / 180;
    U.uSun.value.set(Math.cos(az) * Math.cos(el), Math.sin(el), -Math.sin(az) * Math.cos(el));
    const w = sm(el, .0, .55), k2 = sm(el, -.01, .16);
    U.uSunCol.value.setRGB(1, .50 + .42 * w, .22 + .58 * w).multiplyScalar(k2 * (2.4 + 1.6 * w));
    sun.color.copy(U.uSunCol.value); sun.intensity = 1.15; sun.position.copy(U.uSun.value).multiplyScalar(120); sun.visible = k2 > .001;
    U.uLamp.value = .16 + .84 * sm(t, .18, .50);
    env?.dispose(); env = pmrem.fromScene(envScene, 0, 1, 100); scene.environment = env.texture; renderer.shadowMap.needsUpdate = true; dirty = true; }

  let fly = null; const V = a => new THREE.Vector3(...a);
  function go(id, instant) { const v = VIEWS[id]; S.view = id; ctl.autoRotate = false; ctl.minDistance = 0; ctl.maxDistance = 1e4;
    const wide = camera.aspect < 1 ? Math.min(1.45, .62 / camera.aspect + .55) : 1, fov = Math.min(100, v.fov * (v.inside ? 1 : wide));
    const a = { p: camera.position.clone(), t: ctl.target.clone(), f: camera.fov, i: S.inside }, b = { p: V(v.p), t: V(v.t), f: fov, i: v.inside ? 1 : 0 };
    const end = () => { ctl.minDistance = v.near; ctl.maxDistance = v.far; ctl.enabled = true; };
    const put = q => { camera.position.lerpVectors(a.p, b.p, q); camera.position.y += Math.sin(q * Math.PI) * Math.min(14, a.p.distanceTo(b.p) * .10) * (a.i || b.i ? .25 : 1); ctl.target.lerpVectors(a.t, b.t, q); camera.fov = a.f + (b.f - a.f) * q; S.inside = a.i + (b.i - a.i) * q; camera.updateProjectionMatrix(); };
    if (instant) { put(1); end(); return; } ctl.enabled = false; const t0 = performance.now(), T = 2600;
    fly = now => { const q = Math.min(1, (now - t0) / T), e = q < .5 ? 4 * q ** 3 : 1 - (-2 * q + 2) ** 3 / 2; put(e); if (q >= 1) { fly = null; end(); } }; }

  let dpr = Math.min(devicePixelRatio, small ? 1.5 : 2), W = 0, H = 0;
  function size() { const w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return; W = w; H = h; camera.aspect = w / h; camera.updateProjectionMatrix();
    renderer.setPixelRatio(dpr); renderer.setSize(w, h, false); comp.setPixelRatio(dpr); comp.setSize(w, h); dirty = true; }
  const ro = new ResizeObserver(size); ro.observe(canvas); size();
  let on = true; const io = new IntersectionObserver(e => { on = e[0].isIntersecting; }); io.observe(canvas);
  let prev = performance.now(), slow = 0, frames = 0;
  function frame(now) { requestAnimationFrame(frame); if (!on || document.hidden) { prev = now; return; } const dt = Math.min(100, now - prev); prev = now; U.uTime.value += dt / 1000;
    if (++frames > 40) { slow = slow * .95 + dt * .05; if (slow > 34 && dpr > .75) { dpr = Math.max(.75, dpr * .8); slow = 16; frames = 0; size(); } }
    fly?.(now); ctl.update(); if (camera.position.y < .9) camera.position.y = .9;
    renderer.toneMappingExposure = exposure(); comp.render(); }
  function exposure() { const d = U.uDay.value, n = U.uNight.value, i = S.inside; return 1.32 * (1 - d * .45 * (1 - i) + d * i * .9 - i * .12 + n * .2); }
  setTime(S.t); go('shore', true);
  ctl.addEventListener('start', () => { ctl.autoRotate = false; });
  if (!matchMedia('(prefers-reduced-motion:reduce)').matches) { ctl.autoRotate = true; ctl.autoRotateSpeed = .18; }
  requestAnimationFrame(frame);
  const zoom = k => { const v = camera.position.clone().sub(ctl.target), l = Math.min(ctl.maxDistance, Math.max(ctl.minDistance, v.length() * k)); camera.position.copy(ctl.target).add(v.setLength(l)); };
  const turn = a => { const v = camera.position.clone().sub(ctl.target).applyAxisAngle(new THREE.Vector3(0, 1, 0), a); camera.position.copy(ctl.target).add(v); ctl.autoRotate = false; };
  return { setTime, go, zoom, turn, state: S, frameOnce() { fly = null; ctl.update(); renderer.toneMappingExposure = exposure(); comp.render(); }, renderer, camera, ctl };
}

async function bytes(url, cb) { const r = await fetch(url); if (!r.ok) throw Error(url + ' ' + r.status); const total = 5.3e6, rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; cb?.(n, total); }
  const o = new Uint8Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o.buffer; }
