const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const code = readFileSync(join(__dirname, '../web/app.js'), 'utf8');

function element() {
  return {_value:'', get value(){return this._value;}, set value(v){this._value=String(v);},
    files:[], checked:false, disabled:false, children:[], events:{},
    classList:{toggle(){}}, setAttribute(){},
    addEventListener(event, fn){this.events[event] = fn;},
    append(...items){this.children.push(...items);},
    replaceChildren(...items){this.children = items; this.value = items[0]?.value ?? '';}};
}

async function harness(cameras, failure = false) {
  const ids = Object.fromEntries(['detect-form','notice','lane','ic','image','submit','use-truck-region',
    'camera-info','status','baseline-status','baseline-time','final-status','retry-time','total-time',
    'result-grid','detection-table','results'].map(id => [id, element()]));
  const requests = [];
  const baseline = {detected:false, detections:[], inference_time_ms:1};
  const result = {ic:null,lane:null,image_width:32,image_height:24,detected:false,baseline,
    redetection_attempted:false,redetection:null,processing_time_ms:2,original_image:'abc',detections:[]};
  const context = vm.createContext({document:{getElementById:id=>ids[id], createElement:element, createElementNS:element},
    FormData:class extends Map {constructor(){super();}},
    fetch:async(url, options)=>{
      if(url==='/cameras'){
        if(failure)throw new Error('Unavailable');
        return {ok:true,json:async()=>({cameras})};
      }
      requests.push(options);
      return {ok:true,json:async()=>result};
    }});
  vm.runInContext(code, context);
  await new Promise(resolve=>setImmediate(resolve));
  return {ids,requests,result,context};
}

test('OFF permits submission without masks and sends explicit false', async()=>{
  const {ids,requests} = await harness([]);
  ids.image.files = [{}]; ids.image.events.change();
  assert.equal(ids.ic.disabled,true); assert.equal(ids.lane.disabled,true);
  assert.equal(ids.submit.disabled,false);
  await ids['detect-form'].events.submit({preventDefault(){}});
  assert.equal(requests[0].body.get('use_truck_region'),'false');
  assert.equal(ids['result-grid'].children.length,2);
});

test('camera fetch failure leaves baseline detection available', async()=>{
  const {ids} = await harness([],true);
  ids.image.files = [{}]; ids.image.events.change();
  assert.equal(ids.submit.disabled,false);
  ids['use-truck-region'].checked = true; ids['use-truck-region'].events.change();
  assert.equal(ids.submit.disabled,true);
});

test('ON enables selectors, sends true, renders retry cards only after retry', async()=>{
  const {ids,requests,result} = await harness([{ic:252,lane:3}]);
  ids.image.files = [{}]; ids['use-truck-region'].checked = true;
  ids['use-truck-region'].events.change();
  assert.equal(ids.ic.disabled,false); assert.equal(ids.lane.disabled,false);
  assert.equal(ids.submit.disabled,false);
  result.redetection_attempted = true;
  result.redetection = result.baseline; result.truck_region_image = 'abc';
  await ids['detect-form'].events.submit({preventDefault(){}});
  assert.equal(requests[0].body.get('use_truck_region'),'true');
  assert.equal(ids['result-grid'].children.length,4);
  ids['use-truck-region'].checked = false; ids['use-truck-region'].events.change();
  assert.equal(ids.ic.disabled,true); assert.equal(ids.lane.disabled,true);
});
