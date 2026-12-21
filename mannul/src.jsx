import React,{useState} from "react";
import {createRoot} from "react-dom/client";
import Markdown from "react-markdown";
import {dimensions,replay,ready,stats} from "./scoring";
import "./style.css";

async function fileJSON(file){return JSON.parse(await file.text());}
function download(name,data){
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function Upload({label,run,onError}){
  return <label className="button">{label}<input type="file" accept=".json" onChange={async e=>{
    const f=e.target.files[0];e.target.value="";if(f)try{await run(await fileJSON(f));}catch(err){onError(err.message);}
  }}/></label>;
}
function App(){
 const [batch,setBatch]=useState(null),[record,setRecord]=useState(null),[index,go]=useState(0),[msg,note]=useState(""),[report,setReport]=useState(null);
 function open(b){
   if(typeof b.batch!=="string"||b.samples?.length!==50||!b.samples.every((x,i)=>x.id===i+1&&["reference","A","B"].every(k=>typeof x[k]==="string"&&x[k].trim())))throw Error("请选择包含50个配对样本的 review.json");
   const saved=localStorage.getItem("mannul:"+b.batch);
   const r=saved?JSON.parse(saved):{version:1,batch:b.batch,events:[]};const rows=replay(b,r);
   setBatch(b);setRecord(r);go(Math.max(0,b.samples.findIndex(x=>!rows.get(x.id).vote)));setReport(null);note("");
 }
 const rows=batch&&replay(batch,record),item=batch?.samples[index],row=item&&rows.get(item.id),counts=rows&&stats(rows);
 function edit(fields){
   const next={...record,events:[...record.events,{...fields,id:item.id,time:new Date().toISOString()}]};
   try{replay(batch,next);localStorage.setItem("mannul:"+batch.batch,JSON.stringify(next));setRecord(next);note("");}
   catch(e){note("保存失败："+e.message);}
 }
 function importStats(r){const imported=replay(batch,r);setReport({rows:imported,data:stats(imported)});note("");}
 function reveal(key){
   if(key.batch!==batch.batch||!batch.samples.every(x=>["A","B"].includes(key.mapping?.[x.id]?.semantic)))throw Error("管理员映射与批次不匹配");
   setReport({...report,data:stats(report.rows,key)});
 }
 return <><header><div><small>MEETING SUMMARY STUDY</small><h1>会议摘要盲评</h1></div>{counts&&<aside>已评 {counts.n} / 50 <b>A {counts.votes.A}　 B {counts.votes.B}　 平局 {counts.votes.tie}</b></aside>}</header>
 <main>{msg&&<p role="alert">{msg}</p>}
 {!batch?<section><h2>载入审核样本</h2><p>选择研究者提供的 review.json。再次打开同一批次会恢复本浏览器中的评分。</p><Upload label="选择样本文件" run={open} onError={note}/></section>:<>
 <nav><button disabled={!index} onClick={()=>go(index-1)}>← 上一份</button><select aria-label="选择样本" value={index} onChange={e=>go(+e.target.value)}>{batch.samples.map((x,i)=><option key={i} value={i}>样本 {i+1} / 50 {rows.get(x.id).vote?"✓":""}</option>)}</select><button disabled={index===49} onClick={()=>go(index+1)}>下一份 →</button></nav>
 <section><h2>参考答案</h2><Markdown>{item.reference}</Markdown></section>
 <p>1 很差 · 2 较差 · 3 一般 · 4 良好 · 5 优秀。参考答案未提及的信息，单凭缺失不能判为错误。</p>
 <div className="grid">{["A","B"].map(s=><section key={s}><h2>摘要 {s}</h2><article><Markdown>{item[s]}</Markdown></article>{dimensions.map(([k,title,hint])=><fieldset key={k}><legend>{title}</legend><small>{hint}</small><div>{[1,2,3,4,5].map(v=><button key={v} aria-pressed={row[s][k]===v} onClick={()=>edit({kind:"score",side:s,metric:k,value:v})}>{v}</button>)}</div></fieldset>)}</section>)}</div>
 <section><h2>整体偏好</h2><p>完成双方评分后，选择更适合作为本次会议纪要的一份。</p>{["A","tie","B"].map(v=><button key={v} disabled={!ready(row)} aria-pressed={row.vote===v} onClick={()=>edit({kind:"vote",value:v})}>{v==="tie"?"平局":"选择 "+v}</button>)}</section>
 <footer><button onClick={()=>download("ratings-"+batch.batch+".json",record)}>导出评分记录</button><Upload label="导入记录并统计" run={importStats} onError={note}/></footer>
 {report&&<section><h2>导入记录统计</h2><p>完成 {report.data.n} / 50　{Object.entries(report.data.votes).map(([k,v])=>k+" "+v).join("　")}</p><table><thead><tr><th>平均评分</th>{Object.keys(report.data.means).map(g=><th key={g}>{g}</th>)}</tr></thead><tbody>{dimensions.map(([k,t])=><tr key={k}><td>{t}</td>{Object.values(report.data.means).map((g,i)=><td key={i}>{g[k]?.toFixed(2)??"—"}</td>)}</tr>)}</tbody></table><Upload label="研究者载入映射，按方法统计" run={reveal} onError={note}/><button onClick={()=>download("statistics.json",report.data)}>导出统计</button></section>}</>}</main></>;
}
createRoot(document.getElementById("root")).render(<App/>);
