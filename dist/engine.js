const stop=new Set('a an and are as at be by can do does for from how i in is it of on or our should the their this to what when where which who why will with would my me many much long'.split(' '));
function terms(text){
  return [...new Set((text.toLowerCase().match(/[a-z0-9]+/g)||[]).filter(w=>!stop.has(w)).map(w=>w.length>4?w.replace(/(ing|s)$/,''):w))];
}
export function retrieve(question,documents){
  const query=terms(question);
  const chunks=[];
  for(const doc of documents){
    doc.text.split(/\r?\n/).forEach((line,index)=>{
      const words=line.trim().split(/\s+/).filter(Boolean);
      for(let i=0;i<words.length;i+=80){
        const text=words.slice(i,i+100).join(' ');
        chunks.push({name:doc.name,line:index+1,text,terms:terms(text)});
      }
    });
  }
  const frequencies=new Map(query.map(w=>[w,chunks.filter(c=>c.terms.includes(w)).length]));
  const candidates=chunks.map(c=>{
    const hits=query.filter(w=>c.terms.includes(w));
    const score=hits.reduce((s,w)=>s+Math.log(1+(chunks.length+.5)/(frequencies.get(w)+.5)),0);
    return {...c,score,coverage:hits.length/Math.max(query.length,1)};
  }).filter(c=>c.score>0 && c.coverage>=.4).sort((a,b)=>b.score-a.score).slice(0,3);
  return {count:chunks.length,candidates};
}
