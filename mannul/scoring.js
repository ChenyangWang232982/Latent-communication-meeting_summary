export const dimensions = [
  ["coverage","要点覆盖","参考答案中的重要信息保留了多少？"],
  ["agreement","信息一致","涉及相同事项时，人物、结论和条件与参考答案一致吗？"],
  ["clarity","表达清晰","归属和指代清楚吗？读者能否理解会议结果？"],
  ["brevity","简洁去重","各条信息是否简洁，避免了重复和无关内容？"]
];
export function replay(batch, record){
  if(record.batch!==batch.batch || record.version!==1 || !Array.isArray(record.events)) throw Error("记录与当前批次不匹配");
  const rows = new Map(batch.samples.map(x=>[x.id,{A:{},B:{},vote:null}]));
  for(const e of record.events){
    const row=rows.get(e.id);
    if(!row || !Number.isFinite(Date.parse(e.time))) throw Error("记录含无效样本或时间");
    if(e.kind==="score" && ["A","B"].includes(e.side) && dimensions.some(([k])=>k===e.metric) && Number.isInteger(e.value) && e.value>=1 && e.value<=5){
      row[e.side][e.metric]=e.value;
    }else if(e.kind==="vote" && ["A","B","tie"].includes(e.value) && ready(row)){
      row.vote=e.value;
    }else throw Error("记录含无效评分或偏好");
  }
  return rows;
}
export function ready(row){return ["A","B"].every(s=>dimensions.every(([k])=>row[s][k]));}
export function stats(rows,key){
  const groups=key?["semantic","direct_text"]:["A","B"];
  const votes=Object.fromEntries([...groups,"tie"].map(x=>[x,0]));
  const sums=Object.fromEntries(groups.map(x=>[x,Object.fromEntries(dimensions.map(([k])=>[k,0]))]));
  let n=0;
  for(const [id,r] of rows){
    if(!r.vote) continue;
    const name=s=>key?(key.mapping[id].semantic===s?"semantic":"direct_text"):s;
    n++; votes[r.vote==="tie"?"tie":name(r.vote)]++;
    for(const s of ["A","B"]) for(const [k] of dimensions) sums[name(s)][k]+=r[s][k];
  }
  return {n,votes,means:Object.fromEntries(groups.map(g=>[g,Object.fromEntries(dimensions.map(([k])=>[k,n?sums[g][k]/n:null]))]))};
}
