import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from swarm.utils import ROOT


@pytest.fixture
def node():
    executable = shutil.which("node")
    if executable is None:
        if os.environ.get("CI"):
            pytest.fail("Node.js es obligatorio para verificar el visor web en CI")
        pytest.skip("Node.js no está instalado")
    return executable


@pytest.mark.parametrize("protocol", ["file:", "http:"])
def test_2d_fallback_disables_3d_quality(protocol, node):
    script = """
const assert = require('node:assert/strict');
const elements = {
  view: {value: '3d', querySelector: () => option},
  top: {disabled: false},
  'flight-quality': {disabled: false},
  'flight-notice': {hidden: true},
};
const option = {disabled: false}, listeners = {};
global.window = {};
global.document = {
  getElementById: id => elements[id],
  addEventListener: (event, listener) => { listeners[event] = listener; },
};
global.location = {protocol: process.argv[2]};
require(process.argv[1]);
let updates = 0;
window.Vuelo.enable3D(() => updates++, () => true);
if (global.location.protocol === 'http:') listeners.flight3dfallback();
assert.equal(elements.view.value, 'flight');
assert.equal(option.disabled, true);
assert.equal(elements.top.disabled, true);
assert.equal(elements['flight-quality'].disabled, true);
assert.equal(elements['flight-notice'].hidden, false);
assert.equal(updates, 1);
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo.js"), protocol], check=True)


def test_quality_labels_when_postprocessing_is_unavailable(node):
    script = """
const assert = require('node:assert/strict');
const options = {
  'option[value="high"]': {textContent: 'Alta'},
  'option[value="medium"]': {textContent: 'Media'},
};
const elements = {
  view: {value: '3d', querySelector: () => ({})},
  top: {},
  'flight-quality': {querySelector: selector => options[selector]},
  'flight-notice': {},
  cA: {halfFloat: true},
  cB: {halfFloat: false},
};
global.window = {
  Vuelo3D: {
    available: () => true,
    supportsPostprocessing: canvas => canvas.halfFloat,
  },
};
global.document = {getElementById: id => elements[id], addEventListener() {}};
global.location = {protocol: 'http:'};
require(process.argv[1]);
window.Vuelo.enable3D(() => {}, () => true);
elements.view.onchange();
assert.equal(elements['flight-quality'].disabled, false);
assert.equal(options['option[value="high"]'].textContent, 'Alta (sin postprocesado)');
assert.equal(options['option[value="medium"]'].textContent, 'Media (sin postprocesado)');
elements.cB.halfFloat = true;
elements.view.onchange();
assert.equal(options['option[value="high"]'].textContent, 'Alta');
assert.equal(options['option[value="medium"]'].textContent, 'Media');
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo.js")], check=True)


def test_obstacle_glow_uses_rendered_drone_and_obstacle_positions(node):
    script = """
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync(process.argv[1], 'utf8');
const code = source.slice(source.indexOf('function nearObstacle('), source.indexOf('function batchCity('));
const nearObstacle = new Function(code + '\\nreturn nearObstacle;')();
const position = {x: 0, z: 0}, drones = [{model: {position}}];
const cable = {x: 2, z: 0};
assert.equal(nearObstacle(cable, drones, [false]), false);
position.x = .5;
assert.equal(nearObstacle(cable, drones, [false]), true);
assert.equal(nearObstacle(cable, drones, [true]), false);
const bird = {x: .5, z: 0};
assert.equal(nearObstacle(bird, drones, [false]), true);
bird.z = 2;
assert.equal(nearObstacle(bird, drones, [false]), false);
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo3d.js")], check=True)


def test_chase_excludes_a_landing_drone_only_after_touchdown(node):
    script = """
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync(process.argv[1], 'utf8');
const drawCode = source.slice(source.indexOf('function sameCells('), source.indexOf('function show2D('));
let landed;
const drawFrame = new Function('configure','streetModels','updateCamera','environmentSetting','localCity','mappedCity',
  drawCode + '\\nreturn drawFrame;')(() => {}, undefined, (_view,_now,flags) => { landed = flags; }, () => 'urban', () => false, () => false);
const blocks = [], goals = [];
const scene = {static: blocks, goals};
const view = {blocks, goals, environment: 'urban', drones: [], birds: [], traffic: [], target: {classList: {toggle() {}}}};
const prev = {r: [0,0,1]}, frame = {r: [0,1,1]};
drawFrame(view,scene,frame,prev,null,null,.5);
assert.deepEqual(landed.map(Boolean), [false,false,true]);
drawFrame(view,scene,frame,prev,null,null,1);
assert.deepEqual(landed.map(Boolean), [false,true,true]);
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo3d.js")], check=True)


@pytest.mark.parametrize("extension", ["none", "EXT_color_buffer_float", "EXT_color_buffer_half_float"])
def test_hdr_sky_requires_float_render_targets(extension, node):
    script = r"""
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync(process.argv[1], 'utf8');
const extension = process.argv[2];
class Renderer {
  shadowMap = {};
  getContext() { return {getExtension: name => name === extension ? {} : null}; }
}
class Scene {
  environment = null;
  backgroundRotation = {};
  environmentRotation = {};
  add() {}
}
const color = () => ({setHex() {}});
class Sun { shadow = {}; color = color(); }
class Ambient { color = color(); groundColor = color(); }
class Fog { color = color(); }
class OrbitControls { addEventListener() {} }
class Stub {}
const T = {WebGLRenderer: Renderer, Scene, FogExp2: Fog, PerspectiveCamera: Stub,
  Group: Stub, HemisphereLight: Ambient, DirectionalLight: Sun};
const skyTexture = {}, hdr = {};
const assetsReady = Promise.resolve([hdr]);
const setupCode = source.slice(source.indexOf('function setup('), source.indexOf('function configure('));
const setup = new Function('T','OrbitControls','skyTexture','assetsReady','loadStreetModels','localCity','mappedCity',
  setupCode + '\nreturn setup;')(T, OrbitControls, skyTexture, assetsReady, () => Promise.resolve(), () => false, () => false);
const {world} = setup({hidden: true}, {width: 1, height: 1});
assert.equal(world.background, skyTexture);
assetsReady.then(() => {
  assert.equal(world.background, extension === 'none' ? skyTexture : hdr);
  assert.equal(world.environment, extension === 'none' ? null : hdr);
}).catch(error => { console.error(error); process.exitCode = 1; });
"""
    subprocess.run(
        [node, "-e", script, os.path.join(ROOT, "docs", "vuelo3d.js"), extension], check=True
    )


def test_andean_environment_loads_on_selection_and_preserves_view(node):
    script = """
const assert = require('node:assert/strict');
const environment = {value: 'urban'};
const elements = {view: {value:'flight'}, top: {}, 'flight-quality': {querySelector: () => ({})},
  'flight-environment': environment, 'flight-loading': {}, 'flight-notice': {}};
global.document = {getElementById: id => elements[id], addEventListener() {}};
global.location = {protocol: 'http:'};
let updates = 0, requested = [], finish;
global.window = {Vuelo3D: {
  available: () => true, supportsPostprocessing: () => true,
  loadEnvironment(name) { requested.push(name); return new Promise(resolve => { finish = resolve; }); },
}};
require(process.argv[1]);
window.Vuelo.enable3D(() => updates++, () => true);
elements.view.value = '3d';
elements['flight-quality'].onchange();
assert.deepEqual(requested, []);
environment.value = 'andean';
environment.onchange();
assert.deepEqual(requested, ['andean']);
assert.equal(elements['flight-loading'].hidden, false);
const before = updates;
finish();
queueMicrotask(() => {
  assert.equal(updates, before + 1);
  assert.equal(elements.view.value, '3d');
});
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo.js")], check=True)


def test_environment_retry_clears_only_the_environment_error(node):
    script = r"""
const assert=require('node:assert/strict');
const elements={view:{value:'flight'},top:{},'flight-quality':{querySelector:()=>({})},
  'flight-environment':{value:'hybrid'},'flight-lighting':{},'flight-lighting-control':{},
  'flight-loading':{},'flight-notice':{hidden:true}};
global.document={getElementById:id=>elements[id],addEventListener(){}};
global.location={protocol:'http:'};
let attempt=0;
global.window={Vuelo3D:{available:()=>true,supportsPostprocessing:()=>true,
  loadEnvironment(){return attempt++?Promise.resolve():Promise.reject(new Error('fixture'));}}};
require(process.argv[1]);
(async()=>{
  window.Vuelo.enable3D(()=>{},()=>true);
  const env=elements['flight-environment'], notice=elements['flight-notice'];
  elements.view.value='3d';
  env.onchange();
  await Promise.resolve();
  assert.equal(notice.hidden,false);
  env.value='hybrid';
  env.onchange();
  assert.equal(elements['flight-lighting'].disabled,true);
  await Promise.resolve();
  assert.equal(notice.hidden,true);
  assert.equal(elements['flight-lighting-control'].hidden,false);
  assert.equal(elements['flight-lighting'].disabled,false);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo.js")], check=True)


def test_google_tiles_recenter_without_recreating_the_renderer(node):
    script = """
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {pathToFileURL} = require('node:url');
const docs = process.argv[1];
(async()=>{
  const T = await import(pathToFileURL(docs + '/vendor/three.module.min.js'));
  const origin = new T.Vector3(1000,2000,3000);
  const ellipsoid = {getEastNorthUpFrame: (_,__,___,matrix) => matrix.makeTranslation(...origin)};
  class TilesRenderer {
    constructor(){this.group = new T.Group(); this.manager = {addHandler(){}};}
    registerPlugin(){} setCamera(){} addEventListener(){} setResolutionFromRenderer(){} update(){} dispose(){}
  }
  class Draco {setDecoderPath(){return this;}}
  class Gltf {setDRACOLoader(){return this;}}
  global.document = {createElement: () => ({children:[], append(...items){this.children.push(...items);},remove(){}})};
  global.cancelAnimationFrame = () => {};
  const code = readFileSync(docs + '/google-tiles.js', 'utf8')
    .replace(/^import .*;$/gm, '').replaceAll('export ', '').replaceAll('import.meta.url', JSON.stringify('http://localhost/google-tiles.js'));
  const googleView = new Function('T','TilesRenderer','WGS84_ELLIPSOID','DRACOLoader','GLTFLoader',
    code + '\\nreturn googleView;')(T,TilesRenderer,ellipsoid,Draco,Gltf);
  let attribution;
  const view = {world:new T.Scene(), camera:new T.PerspectiveCamera(), target:{after(node){attribution=node;}}, size:10};
  const tiles = googleView({}, 'salta', view, () => {}, () => {});
  const group = view.world.children[0];
  try {
    assert.deepEqual(attribution.children.map(node=>node.alt).filter(Boolean),['Google Maps']);
    for(const size of [10,16]){
      view.size = size;
      tiles.update();
      const mid = (size-1)/2;
      assert.equal(view.world.children[0], group);
      assert(origin.clone().applyMatrix4(group.matrixWorld).distanceTo(new T.Vector3(mid,-.9,mid)) < 1e-9);
    }
  } finally {tiles.dispose();}
  const ionTiles = googleView({provider:'ion'}, 'salta', view, () => {}, () => {});
  try {
    const logos = attribution.children.filter(node=>node.alt);
    assert.deepEqual(logos.map(node=>node.alt),['Google Maps','Cesium ion']);
    assert.match(logos[1].src,/^https:\\/\\/cesium\\.com\\/logo-kit\\//);
  } finally {ionTiles.dispose();}
})().catch(e => {console.error(e);process.exitCode=1;});
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs")], check=True)


@pytest.mark.parametrize("provider, status", [("google", "403"), ("ion", "401")])
def test_google_key_setup_falls_back_without_resetting_the_view(provider, status, node):
    script = """
const assert = require('node:assert/strict');
const tick = () => new Promise(resolve => setImmediate(resolve));
const opt = {};
const els = Object.fromEntries(['view','top','flight-notice','flight-quality','flight-camera',
  'flight-loading','flight-environment','flight-obstacles','flight-google-config','flight-google-status',
  'flight-google-city','flight-google-key','flight-google-clear','flight-google-provider'].map(id => [id, {
    querySelector: () => opt, setAttribute() {},
  }]));
global.document = { getElementById: id => els[id], addEventListener() {} };
global.location = {protocol:'http:', href:'http://localhost/'};
const storage = new Map();
global.localStorage = {
  getItem: name => storage.get(name), setItem: (name,value) => storage.set(name,value),
  removeItem: name => storage.delete(name),
};
const loads = [];
const [provider, status] = process.argv.slice(2);
global.window = {Vuelo3D: {
  available: () => true, supportsPostprocessing: () => true, useGoogle() {},
  loadEnvironment: async name => loads.push(name),
  loadGoogle: async (key,selected) => {
    assert.equal(selected,provider);
    loads.push(key); throw Error((provider === 'ion' ? 'Cesium ion' : 'Google Maps') + ': HTTP ' + status);
  },
}};
require(process.argv[1]);
(async()=>{
  window.Vuelo.enable3D(() => {}, () => true);
  els['flight-google-provider'].value = provider;
  els.view.value = '3d';
  const env = els['flight-environment'];
  env.value = 'google'; env.onchange();
  await tick();
  assert.deepEqual(loads,['andean']);
  assert.equal(env.value,'andean');
  assert.equal(els['flight-google-config'].hidden,false);
  els['flight-google-key'].value = 'invalid-fixture';
  els['flight-google-config'].onsubmit({preventDefault(){}});
  await tick();
  assert.deepEqual(loads,['andean','invalid-fixture','andean']);
  assert.match(els['flight-google-status'].textContent,new RegExp(status + '.*Metrópolis andina'));
  assert.equal(els['flight-google-key'].value,'');
  assert.equal(els.view.value,'3d');
  assert.equal([...storage.values()].filter(v => v === 'invalid-fixture').length,1);
  els['flight-google-clear'].onclick();
  await tick();
  assert.deepEqual([...storage.values()],[provider]);
  assert.equal(env.value,'andean');
})().catch(e => {console.error(e);process.exitCode=1;});
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo.js"), provider, status], check=True)


def test_valley_relief_starts_beyond_the_orbit_limit(node):
    script = """
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {pathToFileURL} = require('node:url');
const docs = process.argv[1];
(async()=>{
  const T = await import(pathToFileURL(docs + '/vendor/three.module.min.js'));
  const source = readFileSync(docs + '/ciudad-andina.js', 'utf8');
  const terrainCode = source.slice(source.indexOf('export const andeanOrbitRadius'),source.indexOf('const ridgeGeometries'))
    .replace('export const','const');
  const [terrain,limit] = new Function('T',terrainCode + '\\nreturn [valleyTerrain,andeanOrbitRadius];')(T);
  const data = new Uint8ClampedArray([40,0,0,255,40,0,0,255,40,0,0,255,20,0,0,255]);
  global.document = {createElement: () => ({getContext: () => ({
    drawImage(){}, getImageData(){return {data};}
  })})};
  const p = terrain({width:2,height:2}).attributes.position;
  let hasRelief = false;
  for(let i=0;i<p.count;i++){
    const radius = Math.hypot(p.getX(i),p.getZ(i));
    if(radius <= limit+2)assert(p.getY(i)<0);
    else if(p.getY(i)>0)hasRelief=true;
  }
  assert(hasRelief);
})().catch(e => {console.error(e);process.exitCode=1;});
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs")], check=True)


def test_salta_city_reuses_geometry_on_simulator_reset(node):
    script = r"""
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync(process.argv[1], 'utf8');
const code = source.slice(source.indexOf('function sameCells('), source.indexOf('function drawFrame('));
const models = new Map(), calls = [];
const updateScene = new Function('localCity','mappedCity','andeanModels','rebuild','rebuildSaltaPads','rebuildAirborne',
  code + '\nreturn updateScene;')(() => true, name=>name==='salta'||name==='hybrid', models, () => calls.push('city'),
  () => calls.push('pads'), () => calls.push('airborne'));
const scene = {size:12, static:[[0,1],[1,1]], goals:[[10,9]]};
const view = {size:12, blocks:structuredClone(scene.static), goals:structuredClone(scene.goals),
  environment:'salta', level:'high', andeanLow:false, andeanModels:models,
  drones:[{}], birds:[{}], renderer:{shadowMap:{}}};
const frame = {p:[[0,0]], d:[[4,2]]};
updateScene(view, scene, frame, [], 'salta');
assert.deepEqual(calls.splice(0), ['airborne']);
assert.equal(view.renderer.shadowMap.needsUpdate, true);
updateScene(view, scene, frame, [], 'salta');
assert.deepEqual(calls.splice(0), []);
updateScene(view, {...scene,goals:[[11,9]]}, frame, [], 'salta');
assert.deepEqual(calls.splice(0), ['pads','airborne']);
updateScene(view, scene, {...frame,d:[]}, [], 'salta');
assert.deepEqual(calls.splice(0), ['pads','airborne']);
updateScene(view, {...scene,size:13}, frame, [], 'salta');
assert.deepEqual(calls.splice(0), ['city']);
updateScene(view, {...scene,static:[[0,1],[1,2]]}, frame, [], 'salta');
assert.deepEqual(calls.splice(0), ['city']);
updateScene(view, scene, frame, [], 'andean');
assert.deepEqual(calls.splice(0), ['city']);
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo3d.js")], check=True)


def test_salta_decorative_wires_clear_the_flight_band(node):
    script = r"""
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync(process.argv[1], 'utf8');
const {saltaStreetWires, wirePoint} = new Function(
  source.slice(source.indexOf('export function saltaStreetWires'), source.indexOf('export function andeanCity')).replaceAll('export ', '')+
  '\nreturn {saltaStreetWires,wirePoint};')();
for (const n of [8,12,16,24]) {
  const wires=saltaStreetWires(n);
  assert(wires.length>8);
  assert(wires.some(({from,to})=>Math.hypot(to[0]-from[0],to[2]-from[2])>=n));
  for (const wire of wires) {
    const sag=wirePoint(wire,.5)[1];
    assert(sag<(wire.from[1]+wire.to[1])/2);
    for (let i=0;i<=100;i++) {
      const [x,y,z]=wirePoint(wire,i/100);
      if(x>=-.51&&x<=n-.49&&z>=-.51&&z<=n-.49)assert(y>=2.05);
    }
  }
}
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "ciudad-andina.js")], check=True)


def test_salta_building_footprints_stay_outside_flight_area(node):
    script = r"""
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {pathToFileURL} = require('node:url');
const docs = process.argv[1], url=pathToFileURL(docs+'/vendor/three.module.min.js').href;
(async()=>{
  const code = readFileSync(docs+'/salta-osm.js','utf8').replace('"three"', JSON.stringify(url))
    .replace('new URL(`./assets/${name}.json`,import.meta.url)', 'name');
  const {scaleFootprint,outsideFlightArea,buildingHeight,loadDistrict,fitStreetModel}=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
  const T=await import(url);
  const data=JSON.parse(readFileSync(docs+'/assets/salta-osm.json'));
  assert.deepEqual(data.center,[-24.7883,-65.4106]);
  assert(data.buildings.some(([,tags])=>tags.name==='Catedral Basílica de Salta'));
  assert(data.streets.length>0);
  const dense=JSON.parse(readFileSync(docs+'/assets/salta-overture.json'));
  const fallback=JSON.parse(readFileSync(docs+'/assets/salta-blocks.json'));
  assert(dense.buildings.length>5000);
  assert(readFileSync(docs+'/assets/salta-overture.json').length<8000000);
  assert(fallback.blocks.length>100&&fallback.buildings.length>fallback.blocks.length);
  const material=new T.MeshStandardMaterial(), mat={walls:Array(5).fill(material),tile:[material],
    greyRoof:material,towerGlass:[material],towerConcrete:material,road:material,curb:material,
    lawn:material,yard:material,stone:material,stucco:material,iron:material,windowLight:Array(4).fill(material)};
  const shape=(west,east)=>[[[west,-20],[east,-20],[east,20],[west,20]]];
  const synthetic={buildings:[[1,{},shape(60,90)],[2,{height:'9 m'},shape(240,275)]],streets:[],plazas:[]};
  global.fetch=async name=>({ok:true,json:()=>name==='salta-blocks'?{blocks:[],buildings:[]}:synthetic});
  const district=await loadDistrict();
  assert.equal(district.estimated,false);
  const root=new T.Group(), buildings=[],n=12,mid=(n-1)/2;
  const [outside]=scaleFootprint(shape(60,90),mid),[inside]=scaleFootprint(shape(240,275),mid);
  assert(outsideFlightArea(outside,n));
  assert(!outsideFlightArea(inside,n));
  const [nearFacade]=scaleFootprint(shape(294.75,300),mid,9);
  const [pastFacade]=scaleFootprint(shape(310,320),mid,9);
  assert.equal(nearFacade[0][0]-mid,6.75);
  assert(outsideFlightArea(nearFacade,n));
  assert(!outsideFlightArea(nearFacade,n,1.34));
  assert(outsideFlightArea(pastFacade,n,1.34));
  const [rect]=[[[0,0],[1,0],[1,.6],[0,.6]]];
  const fit=fitStreetModel([rect],[[0,-.3,1,-.3]]);
  assert(fit&&fit.w<1&&fit.d<.6&&Math.abs(fit.turn)===Math.PI);
  assert.equal(fitStreetModel([rect,rect],[[0,-.3,1,-.3]]),null);
  assert.equal(fitStreetModel([[[0,0],[1,0],[1,1],[.5,.5],[0,1]]],[[0,-.3,1,-.3]]),null);
  district({root,mid,n,low:false,place(){},tree(){},lamp(){},slab(){},buildingMaterials:mat,buildings});
  assert(root.children.length>0);
  for (const mesh of root.children) {
    const p=mesh.geometry.attributes.position;
    for(let i=0;i<p.count;i++)assert(p.getX(i)<-1.12);
  }
  assert.equal(buildingHeight(22,{height:'20 ft','building:levels':'5'}),6.096);
  assert.equal(buildingHeight(22,{'building:levels':'3'}),9);
  assert.equal(buildingHeight(22,{height:23,'building:levels':'3',avenue:true}),23);
  assert([6,9,12].includes(buildingHeight(22,{})));
  const towers=Array.from({length:200},(_,id)=>buildingHeight(id,{avenue:true})).filter(h=>h>12);
  assert(towers.length>0&&towers.length<60&&towers.every(h=>h>=24&&h<=45));
  global.fetch=async name=>({ok:name!=='salta-overture',json:()=>name==='salta-blocks'?{...synthetic,blocks:[]}:synthetic});
  const estimated=await loadDistrict();
  assert.equal(estimated.estimated,true);
  const fallbackRoot=new T.Group();
  estimated({root:fallbackRoot,mid,n,low:true,place(){},tree(){},lamp(){},slab(){},buildingMaterials:mat,buildings:[]});
  assert(fallbackRoot.children.length>0);
  for(const mesh of fallbackRoot.children){
    const p=mesh.geometry.attributes.position;
    for(let i=0;i<p.count;i++)assert(p.getX(i)<-1.12);
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs")], check=True)


def test_andean_city_preserves_grid_and_batches_geometry(node):
    script = """
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {pathToFileURL} = require('node:url');
const docs = process.argv[1];
(async () => {
  const three = pathToFileURL(docs + '/vendor/three.module.min.js').href;
  const T = await import(three);
  const code = fs.readFileSync(docs + '/ciudad-andina.js','utf8').replace('"three"', JSON.stringify(three));
  const {andeanCity,andeanHorizon} = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
  const root = new T.Group(), pads = [];
  const scene = {size: 10, static: [[2,3],[3,3],[4,6]], goals: [[2,5],[8,6]]};
  const original = JSON.stringify(scene);
  const {buildings,cables} = andeanCity(root,scene,(_,x,z,i) => pads.push([x,z,i]));
  assert.equal(JSON.stringify(scene), original);
  assert.deepEqual(pads, [[2,4,0],[8,3,1]]);
  assert.equal(buildings.length, 2+4*scene.size);
  assert.deepEqual(cables,[{cell:[4,6],position:[4,1.91,3]}]);
  buildings.slice(0,2).forEach(({bounds},i) => {
    const [x,y] = scene.static[i], z = scene.size-1-y;
    assert(bounds.min.x >= x-.5 && bounds.max.x <= x+.5);
    assert(bounds.min.z >= z-.5 && bounds.max.z <= z+.5);
    assert.equal(bounds.max.x-bounds.min.x,1);
    assert(bounds.max.y>=8*.19&&bounds.max.y<=25*.19+.071);
  });
  assert(root.children.every(mesh => mesh.isInstancedMesh||mesh.userData.saltaGeometry));
  assert(buildings.slice(2).every(({bounds})=>bounds.max.y>=8*.19));
  assert(root.children.some(mesh => mesh.count > 100));
  const ray = new T.Raycaster(new T.Vector3(2,6,6),new T.Vector3(0,-1,0));
  assert(ray.intersectObjects(buildings[0].meshes).length > 0);
  ray.ray.origin.z -= .51;
  assert.equal(ray.intersectObjects(buildings[0].meshes).length,0);
  const litBatches = root.children.filter(mesh => mesh.material.emissiveIntensity > 1);
  assert(litBatches.length >= 3);
  const realGeometry = new T.BoxGeometry(12,9,7);
  const realPart = {geometry:realGeometry, mat:new T.MeshStandardMaterial(), matrix:new T.Matrix4()};
  const realAsset = {parts:[realPart], bounds:new T.Box3(new T.Vector3(-6,-4.5,-3.5),new T.Vector3(6,4.5,3.5))};
  const modelCity = new T.Group();
  const modelResult = andeanCity(modelCity,scene,()=>{},{models:new Map(
    ['apartment-block:1','pencil-building:1','adobe-house:1'].map(key=>[key,realAsset])
  )});
  assert(modelCity.children.some(mesh=>mesh.geometry===realGeometry&&mesh.isInstancedMesh));
  assert.deepEqual(modelResult.cables,cables);
  for(const [i,{bounds}] of modelResult.buildings.slice(0,2).entries()){
    const [x,y]=scene.static[i], z=scene.size-1-y;
    assert(bounds.min.x>=x-.5&&bounds.max.x<=x+.5);
    assert(bounds.min.z>=z-.5&&bounds.max.z<=z+.5);
  }
  const hybridCity = new T.Group();
  const originalMaterial = realPart.mat;
  const atlas = new T.Texture();
  originalMaterial.map = atlas;
  const hybrid = andeanCity(hybridCity,scene,()=>{},{hybrid:true,district(){},models:new Map(
    ['apartment-block:1','adobe-house:1'].map(key=>[key,realAsset])
  )});
  const hybridParts = hybridCity.children.filter(mesh=>mesh.geometry===realGeometry);
  assert(hybridParts.length>0&&hybridParts.every(mesh=>mesh.material!==originalMaterial));
  assert.equal(originalMaterial.map,atlas);
  const wire = hybridCity.children.find(mesh=>mesh.userData.saltaGeometry);
  assert(wire?.geometry.index.count>12_000);
  assert(hybrid.buildings.some(({bounds})=>bounds.min.z<-.5));
  assert(hybrid.buildings.slice(0,2).every(({bounds})=>bounds.max.y>=4/3&&bounds.max.y<=8/3+.08));
  const batches = root.children.length;
  andeanHorizon(root,4.5);
  assert.equal(root.children.length,batches+5);
  const overlay = new T.Group();
  const projected = andeanCity(overlay,scene,()=>{},{overlay:true});
  assert.equal(projected.buildings.length,0);
  assert.deepEqual(projected.cables,cables);
  assert(overlay.children.length < 10);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs")], check=True)


def test_imported_drone_camera_faces_the_flight_heading(node):
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {pathToFileURL} = require('node:url');
const docs = process.argv[1];
(async()=>{
  const T = await import(pathToFileURL(docs + '/vendor/three.module.min.js'));
  const source = fs.readFileSync(docs + '/vuelo3d.js','utf8');
  const assets = fs.readFileSync(docs + '/andean-models.js','utf8');
  const flyingModel = new Function('T', 'clone', assets.slice(assets.indexOf('export function modelScale'))
    .replaceAll('export ', '') + '\nreturn flyingModel;')(T, scene=>scene.clone());
  const drone = new Function('T', 'modelAPI', `
    const sphere=new T.SphereGeometry(), cylinder=sphere, rotorDisc=sphere, lightCone=sphere, rim=sphere, plane=sphere;
    const material=(color,props)=>new T.MeshStandardMaterial({color,...props});
    const graphite=material(0), paint=new Proxy({}, {get:()=>graphite}), rotorBlur=graphite, beamMaterial=graphite, shadowMat=graphite;
    const mesh=(parent,geometry,mat,x,y,z)=>{
      const m=new T.Mesh(geometry,mat); m.position.set(x,y,z); parent.add(m); return m;
    };
    const box=(parent,mat,...args)=>mesh(parent,sphere,mat,...args);
  `+source.slice(source.indexOf('function drone('),source.indexOf('function bird('))
    +'\nreturn drone;')(T,{flyingModel});
  const imported=new T.Group();
  const gimbal=new T.Object3D();gimbal.name='gimbal';gimbal.position.z=1;imported.add(gimbal);
  const asset={scene:imported, bounds:new T.Box3(new T.Vector3(-1,-1,-1),new T.Vector3(1,1,1))};
  const parent=new T.Group();
  for (const assetOrFallback of [asset,undefined]) {
    const {model}=drone(parent,0,true,assetOrFallback);
    const lens=assetOrFallback?model.getObjectByName('gimbal'):model.children.find(mesh=>mesh.position.z===-.241);
    model.position.set(3,1.9,5);
    model.rotation.y=Math.PI/3;
    const lensBearing=lens.getWorldPosition(new T.Vector3()).sub(model.position).setY(0).normalize();
    const fpvHeading=new T.Vector3(0,0,-1).applyAxisAngle(new T.Vector3(0,1,0),model.rotation.y);
    assert(lensBearing.dot(fpvHeading)>.999);
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs")], check=True)


def test_chase_frames_active_drones_after_damping(node):
    script = r"""
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {pathToFileURL} = require('node:url');
const docs = process.argv[1];
(async () => {
  const T = await import(pathToFileURL(docs + '/vendor/three.module.min.js'));
  const source = readFileSync(docs + '/vuelo3d.js', 'utf8');
  const cameraCode = source.slice(source.indexOf('const cameraSetting'), source.indexOf('function rebuild'));
  const {updateCamera: update, clearChase, chaseBlocked} = new Function('T', 'cameraLooks', 'document', 'mix', 'reducedMotion','localCity','mappedCity',
    cameraCode + '\nreturn {updateCamera,clearChase,chaseBlocked};')(T, {chase: {fov: 58, near: .1}},
      {getElementById: () => ({value: 'chase'})}, (a,b,t) => a+(b-a)*t, {matches: false},()=>false,()=>false);
  const points = [[0, 1.9, 0], [10, 2, 9], [0, 1.9, 10], [10, 2, 0]];
  const drones = points.map(() => ({
    model: new T.Object3D(), marker: {}, estimate: {}, estimateLink: {},
  }));
  for (const aspect of [1, .65]) {
    const camera = new T.PerspectiveCamera(58, aspect, .1, 120);
    const view = {size: 12, camera, controls: {target: new T.Vector3()}, renderer: {},
      world: {}, drones, avenue: 6, buildings: []};
    drones.forEach(({model},i) => model.position.set(5+i*.25, 1.9, 5));
    update(view, 100, [0,0,0,0]);
    const compactDistance = camera.position.distanceTo(view.controls.target);
    const wall = new T.Mesh(new T.BoxGeometry(4, 4.5, .4), new T.MeshBasicMaterial());
    wall.position.set(5.5, 2.25, 6.5);
    wall.updateMatrixWorld();
    const ray = new T.Raycaster();
    const droneIsBlocked = ({model}) => {
      const direction = model.position.clone().sub(camera.position);
      ray.far = direction.length();
      ray.set(camera.position, direction.normalize());
      return ray.intersectObject(wall).length > 0;
    };
    assert(drones.every(droneIsBlocked));
    view.buildings = [{meshes: [wall], bounds: new T.Box3().setFromObject(wall)}];
    update(view, 116, [0,0,0,0]);
    assert(!drones.some(droneIsBlocked));
    view.buildings = [];
    drones.forEach(({model},i) => model.position.set(...points[i]));
    update(view, 132, [0,0,0,0]);
    assert(camera.position.distanceTo(view.controls.target) > compactDistance);
    camera.updateMatrixWorld();
    for (const {model} of drones)
      for (const x of [-.48,.48]) for (const y of [-.48,.48]) for (const z of [-.48,.48]) {
        const p = new T.Vector3(x,y,z).add(model.position).project(camera);
        assert(Math.abs(p.x) <= .861 && Math.abs(p.y) <= .861 && Math.abs(p.z) < 1);
      }
    update(view, 900, [0,1,1,1]);
    assert(camera.position.distanceTo(view.controls.target) < compactDistance + 1);
    update(view, 1000, [1,1,1,1]);
    assert(camera.position.toArray().every(Number.isFinite));
    view.environment = 'hybrid';
    view.mode = null;
    drones.forEach(({model},i) => model.position.set(5+i*.25, 1.34, 5));
    update(view, 1100, [0,0,0,0]);
    assert(camera.position.y >= 1.57 && camera.position.y <= 1.70, camera.position.y);
    drones.forEach(({model},i) => model.position.set(...points[i]));
    drones[3].model.position.y = .62;
    update(view, 1200, [0,0,0,0]);
    camera.updateMatrixWorld();
    for (const {model} of drones)
      for (const x of [-.48,.48]) for (const y of [-.48,.48]) for (const z of [-.48,.48]) {
        const p = new T.Vector3(x,y,z).add(model.position).project(camera);
        assert(Math.abs(p.x) <= .861 && Math.abs(p.y) <= .861 && Math.abs(p.z) < 1);
      }
    const ring = [];
    for (const [x,z,w,d] of [[6,4.35,5,.2],[6,5.65,5,.2],[4.35,5,.2,1.5],[7.65,5,.2,1.5]]) {
      const mesh = new T.Mesh(new T.BoxGeometry(w,6,d),new T.MeshBasicMaterial());
      mesh.position.set(x,3,z);
      mesh.updateMatrixWorld();
      ring.push({meshes:[mesh],bounds:new T.Box3().setFromObject(mesh)});
    }
    drones.forEach(({model},i) => model.position.set(5+i*.25, 1.9, 5));
    const bounds = new T.Box3().setFromPoints(drones.map(d => d.model.position)).expandByScalar(.48);
    const target = bounds.getCenter(new T.Vector3());
    const oppositeEnds = [[0,1.34,1],[11,1.34,1],[0,1.34,10],[11,1.34,10]];
    drones.forEach(({model},i) => {model.position.set(...oppositeEnds[i]);model.rotation.y=Math.PI;});
    view.buildings = ring;
    update(view, 1250, [0,0,0,0]);
    assert(camera.position.x>=-.43&&camera.position.x<=11.43&&
           camera.position.z>=-.43&&camera.position.z<=11.43, camera.position.toArray());
    assert(!chaseBlocked(camera.position,drones,ring,.15));
    drones.forEach(({model},i) => model.position.set(5+i*.25, 1.9, 5));
    camera.position.copy(target).add(new T.Vector3(0,1,4));
    clearChase(camera.position,target,bounds,camera,drones,ring,0);
    const offset = camera.position.clone().sub(target);
    assert(Math.atan2(offset.y,Math.hypot(offset.x,offset.z)) > T.MathUtils.degToRad(80));
    for (const {model} of drones) {
      const direction = model.position.clone().sub(camera.position);
      ray.far = direction.length();
      ray.set(camera.position, direction.normalize());
      assert.equal(ray.intersectObjects(ring.flatMap(item => item.meshes)).length, 0);
    }
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs")], check=True)


def test_overhead_shortcut_restores_previous_camera(node):
    script = """
const assert = require('node:assert/strict');
const attrs = {};
const elements = {
  view: {value: '3d', querySelector: () => ({})},
  top: {setAttribute: (key, value) => attrs[key] = value},
  'flight-quality': {},
  'flight-camera': {value: 'orbit'},
  'flight-notice': {},
};
global.window = {};
global.document = {getElementById: id => elements[id], addEventListener() {}};
global.location = {protocol: 'http:'};
require(process.argv[1]);
let updates = 0;
window.Vuelo.enable3D(() => updates++, () => true);
elements.top.onclick();
assert.equal(elements['flight-camera'].value, 'top');
assert.equal(attrs['aria-pressed'], 'true');
elements.top.onclick();
assert.equal(elements['flight-camera'].value, 'orbit');
assert.equal(attrs['aria-pressed'], 'false');
assert.equal(updates, 2);
"""
    subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "vuelo.js")], check=True)


class _AssetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[tuple[str, str]] = []
        self.nav_links: list[tuple[str, str | None]] = []
        self.importmaps: list[str] = []
        self._in_nav = False
        self._in_importmap = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = dict(attrs)
        if tag == "nav" and "viewer-nav" in (amap.get("class") or ""):
            self._in_nav = True
        if tag == "a" and amap.get("href"):
            href = amap["href"]
            self.refs.append(("href", href))
            if self._in_nav:
                self.nav_links.append((href, amap.get("aria-current")))
        if tag == "link" and amap.get("href"):
            self.refs.append(("href", amap["href"]))
        if tag in ("script", "img") and amap.get("src"):
            self.refs.append(("src", amap["src"]))
        if tag == "script" and amap.get("type") == "importmap":
            self._in_importmap = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "nav" and self._in_nav:
            self._in_nav = False
        if tag == "script" and self._in_importmap:
            self.importmaps.append("".join(self._buf))
            self._in_importmap = False

    def handle_data(self, data: str) -> None:
        if self._in_importmap:
            self._buf.append(data)


def _is_relative_asset(url: str) -> bool:
    return not url.startswith(("http://", "https://", "//", "#", "data:", "mailto:", "javascript:"))


@pytest.mark.parametrize("page", ["index.html", "simulador.html", "entorno3d.html"])
def test_docs_html_links_scripts_and_navigation_are_valid(page: str):
    docs_dir = Path(ROOT) / "docs"
    html_path = docs_dir / page
    assert html_path.is_file(), f"Missing docs page: {page}"
    text = html_path.read_text(encoding="utf-8")
    assert "solsalasdata-arch" not in text, f"Stale repository URL in {page}"

    parser = _AssetParser()
    parser.feed(text)

    # Every relative href/src must exist inside docs/
    for attr, target in parser.refs:
        if not _is_relative_asset(target):
            continue
        clean = target.split("?", 1)[0].split("#", 1)[0]
        resolved = (docs_dir / clean).resolve()
        assert resolved.is_relative_to(docs_dir.resolve()), f"{page}: {attr}={target!r} escapes docs/"
        assert resolved.is_file(), f"{page}: broken relative {attr}={target!r}"

    # Every importmap entry pointing to a local file must exist inside docs/
    for raw_map in parser.importmaps:
        mapping = json.loads(raw_map).get("imports", {})
        for specifier, target in mapping.items():
            if _is_relative_asset(target):
                resolved = (docs_dir / target).resolve()
                assert resolved.is_file(), f"{page}: broken importmap {specifier!r} -> {target!r}"

    # Every static relative ES module import inside inline <script type="module"> must exist
    for match in re.finditer(r"""\bfrom\s+["'](\./[^"']+)["']""", text):
        rel = match.group(1)
        assert (docs_dir / rel).resolve().is_file(), f"{page}: broken module import {rel!r}"

    # Cohesive cross-page navigation across all three viewers
    nav_hrefs = {href for href, _ in parser.nav_links}
    assert {"index.html", "simulador.html", "entorno3d.html"}.issubset(nav_hrefs), (
        f"{page}: navigation missing viewer links ({nav_hrefs})"
    )
    active = [href for href, current in parser.nav_links if current == "page"]
    assert active == [page], f"{page}: expected aria-current='page' on {page!r}, got {active!r}"


def test_docs_escenas3d_index_and_assets_exist():
    docs_dir = Path(ROOT) / "docs"
    index_path = docs_dir / "escenas3d" / "indice.json"
    assert index_path.is_file()
    entries = json.loads(index_path.read_text(encoding="utf-8"))
    assert len(entries) >= 4
    for entry in entries:
        scene_file = docs_dir / "escenas3d" / f"{entry['id']}.json"
        assert scene_file.is_file(), f"Missing 3D scene JSON: {scene_file}"

