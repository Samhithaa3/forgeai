import {pipeline,env} from './assets/runtime/transformers.min.js';
import {retrieve} from './engine.js';
const nativeFetch=self.fetch.bind(self);
const assets=new URL('./assets/',self.location.href);
env.allowRemoteModels=false;
env.allowLocalModels=true;
env.useBrowserCache=false;
env.localModelPath=assets.href;
env.backends.onnx.wasm.numThreads=1;
env.backends.onnx.wasm.wasmPaths=new URL('runtime/',assets).href;
let answerer;
let activeId;
const send=(kind,fields={})=>postMessage({id:activeId,kind,...fields});
self.fetch=async(input,init)=>{
  const url=new URL(typeof input==='string'?input:input.url||input,self.location.href);
  if(!url.pathname.endsWith('/qa/onnx/model_quantized.onnx')) return nativeFetch(input,init);
  const response=await nativeFetch(new URL('qa/onnx/weights.json',assets));
  if(!response.ok)throw Error('Model manifest could not be loaded.');
  const manifest=await response.json();
  const weights=new Uint8Array(manifest.bytes);
  let offset=0;
  for(const part of manifest.parts){
    const file=await nativeFetch(new URL('qa/onnx/'+part.file,assets));
    if(!file.ok)throw Error('Could not load '+part.file);
    const bytes=new Uint8Array(await file.arrayBuffer());
    if(bytes.length!==part.bytes)throw Error('Incomplete model download.');
    weights.set(bytes,offset);
    offset+=bytes.length;
    send('progress',{percent:Math.round(100*offset/weights.length)});
  }
  return new Response(weights,{headers:{'Content-Type':'application/octet-stream','Content-Length':String(offset)}});
};
self.onmessage=async({data})=>{
  activeId=data.id;
  try{
    const {count,candidates}=retrieve(data.question,data.documents);
    send('event',{message:'Indexed '+count+' passages across '+data.documents.length+' documents.'});
    send('event',{message:'Selected '+candidates.length+' passages by query-term coverage and rarity.'});
    if(!candidates.length){send('done',{answer:null,reason:'No passage matched enough of the question. Add a relevant source or ask a more specific question.'});return;}
    if(!answerer){
      send('event',{message:'Loading the local DistilBERT model.'});
      answerer=await pipeline('question-answering','qa',{quantized:true});
    }
    send('event',{message:'Running answer extraction on '+candidates.length+' candidate passages.'});
    const answers=[];
    for(const c of candidates){
      const out=await answerer(data.question,c.text);
      const start=c.text.toLowerCase().indexOf(out.answer.trim().toLowerCase());
      if(!out.answer.trim()||start<0||out.score<.07)continue;
      answers.push({name:c.name,line:c.line,text:c.text,start,answer:c.text.slice(start,start+out.answer.trim().length),rank:out.score*c.score});
    }
    answers.sort((a,b)=>b.rank-a.rank);
    if(!answers.length){send('done',{answer:null,reason:'The model could not extract a sufficiently supported answer.',candidate:candidates[0]});return;}
    send('event',{message:'Verified the extracted words against the saved source passage.'});
    send('done',answers[0]);
  }catch(error){send('error',{message:error.message||String(error)});}
};
