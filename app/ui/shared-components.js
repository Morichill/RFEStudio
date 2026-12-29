'use strict';
(function(){
 const locales=['ru','en','zh'];
 const catalogFormat='Studio.ui-catalog/1',archiveFormat='Studio.ui-catalog-archive/1';
 const title={ru:'Общие компоненты интерфейса',en:'Shared interface components',zh:'通用界面组件'};
 const words={
  language:['Язык примера','Demo language','示例语言'],
  nav:['Панели расчёта','Calculation panels','计算面板'],
  incident:['Показатель преломления падающей среды','Incident refractive index','入射介质折射率'],
  exit:['Показатель преломления второй среды','Exit refractive index','出射介质折射率'],
  calculate:['Рассчитать','Calculate','计算'],
  exportCatalog:['Скачать каталог и экраны','Download catalog and screens','下载目录和界面'],
  openCatalog:['Открыть каталог или архив JSON','Open catalog or JSON archive','打开目录或 JSON 归档'],
  reset:['Вернуть пример','Reset example','恢复示例'],
  pending:['Изменены входные данные. Выполните расчёт.','Inputs changed. Calculate to refresh.','输入已更改。请重新计算。'],
  ready:['Результат готов','Result ready','结果已就绪'],
  invalid:['Проверьте поле','Check field','请检查字段'],
  bounds:['Введите число от 1 до 10','Enter a number from 1 to 10','请输入 1 到 10 之间的数字']
 };
 const panels=['inputs','results'],quantities=['R','T'];
 const commandContract={
  showInputs:{panel:'inputs',key:'ArrowLeft'},
  showResults:{panel:'results',key:'ArrowRight'},
  calculate:{panel:'inputs',key:'Control+Enter'},
  exportCatalog:{panel:'results',key:'button'}
 };
 function check(ok,field){if(!ok)throw new RangeError(field)}
 function labelSet(value,field){
  return Object.fromEntries(locales.map(locale=>{
   const text=value?.[locale];
   check(typeof text==='string'&&text.trim()&&text.length<=100&&!/[\x00-\x1f\x7f]/.test(text),field+'.'+locale);
   return [locale,text];
  }));
 }
 function index(value,key){
  check(Number.isFinite(value)&&value>=1&&value<=10,key);
  return value;
 }
 function solve(demo){
  check(demo?.model==='normal-incidence-interface','demo.model');
  const a=index(demo.nIncident,'demo.nIncident'),b=index(demo.nExit,'demo.nExit');
  const R=((a-b)/(a+b))**2;
  return {R,T:1-R};
 }
 function read(raw){
  check(typeof raw==='string'&&new TextEncoder().encode(raw).length<=48000,'size');
  let file;
  try{file=JSON.parse(raw.replace(/^\uFEFF/,''))}catch{throw new RangeError('JSON')}
  if(file?.format===archiveFormat)file=file.catalog;
  check(file?.format===catalogFormat,'format');
  const headings=Object.fromEntries(panels.map(id=>[id,labelSet(file.panels?.[id],'panels.'+id)]));
  const names=Object.fromEntries(quantities.map(id=>{
   const field='quantities.'+id,quantity=file.quantities?.[id];
   check(quantity?.unit==='1',field+'.unit');
   return [id,{unit:'1',names:labelSet(quantity.names,field+'.names')}];
  }));
  check(Array.isArray(file.commands)&&file.commands.length===Object.keys(commandContract).length,'commands');
  const seen=new Set(),commands=file.commands.map((item,i)=>{
   const key='commands['+i+']',id=item?.id;
   check(typeof id==='string'&&Object.hasOwn(commandContract,id)&&!seen.has(id),key+'.id');
   seen.add(id);
   const target=commandContract[id];
   check(item.panel===target.panel,key+'.panel');
   check(item.key===target.key,key+'.key');
   return {id,panel:target.panel,key:target.key};
  });
  solve(file.demo);
  const {model,nIncident,nExit}=file.demo;
  return {format:catalogFormat,panels:headings,commands,quantities:names,demo:{model,nIncident,nExit}};
 }
 const word=(locale,key)=>words[key][locales.indexOf(locale)];
 function screens(catalog){
  const values=solve(catalog.demo);
  return locales.map(locale=>({
   locale,panels:{inputs:catalog.panels.inputs[locale],results:catalog.panels.results[locale]},
   status:{pending:word(locale,'pending'),ready:word(locale,'ready'),invalid:word(locale,'invalid')},
   quantities:quantities.map(id=>({id,label:catalog.quantities[id].names[locale],unit:catalog.quantities[id].unit,value:values[id]}))
  }));
 }
 function archive(catalog){return {format:archiveFormat,catalog,screens:screens(catalog)}}
 function mount(root,source,{locale='ru',download}){
  let catalog=read(source),state='pending',field='',values;
  const d=root.ownerDocument;
  function element(tag,key,parent){
   const el=d.createElement(tag);
   if(key)el.dataset.ui=key;
   parent.append(el);
   return el;
  }
  function button(key,parent,callback){
   const el=element('button',key,parent);
   el.type='button';
   el.onclick=callback;
   return el;
  }
  root.classList.add('shared-ui');
  const tools=element('div','tools',root);
  const langLabel=element('label','language',tools),langText=element('span',null,langLabel);
  const langSelect=element('select','language-select',langLabel);
  for(const [id,title] of [['ru','Русский'],['en','English'],['zh','简体中文']]){
   const option=element('option',null,langSelect);
   option.value=id;
   option.textContent=title;
  }
  langSelect.value=locales.includes(locale)?locale:'ru';
  const fileLabel=element('label','import-label',tools),fileText=element('span',null,fileLabel);
  const file=element('input','import',fileLabel);
  file.type='file';file.accept='.json';
  const reset=button('reset',tools,()=>{
   file.value='';
   apply(read(source));
  });
  const nav=element('div','tabs',root);
  nav.setAttribute('role','tablist');
  const tabs={},sections={};
  for(const id of panels){
   const tab=button('tab-'+id,nav,()=>select(id));
   tab.id='study-panel-tab-'+id;
   tab.setAttribute('role','tab');
   const section=element('section',id,root);
   section.id='study-panel-'+id;
   section.setAttribute('role','tabpanel');
   section.setAttribute('aria-labelledby',tab.id);
   tab.setAttribute('aria-controls',section.id);
   tabs[id]=tab;sections[id]=section;
  }
  const fields={};
  for(const [id,key] of [['nIncident','incident'],['nExit','exit']]){
   const label=element('label',key,sections.inputs);
   const text=element('span',null,label),input=element('input',id,label);
   input.type='number';input.min=1;input.max=10;input.step='any';
   input.oninput=()=>{state='pending';field='';values=null;paint()};
   fields[id]={input,text,key};
  }
  const run=button('calculate',sections.inputs,()=>calculate());
  run.setAttribute('aria-keyshortcuts','Control+Enter');
  const output=element('dl','values',sections.results);
  const save=button('export',sections.results,()=>{
   if(!values)return;
   const packet={...catalog,demo:{...catalog.demo,nIncident:fields.nIncident.input.valueAsNumber,nExit:fields.nExit.input.valueAsNumber}};
   download('studio-components.json',JSON.stringify(archive(packet),null,2));
  });
  const status=element('p','status',root);
  status.setAttribute('role','status');

  function select(id,focus=false){
   for(const name of panels){
    const selected=id===name;
    tabs[name].setAttribute('aria-selected',String(selected));
    tabs[name].tabIndex=selected?0:-1;
    sections[name].hidden=!selected;
   }
   if(focus)tabs[id].focus();
  }
  function paint(){
   const lang=langSelect.value,t=key=>word(lang,key);
   root.lang=lang==='zh'?'zh-Hans':lang;
   langText.textContent=t('language');fileText.textContent=t('openCatalog');reset.textContent=t('reset');
   nav.setAttribute('aria-label',t('nav'));
   for(const id of panels)tabs[id].textContent=catalog.panels[id][lang];
   for(const {text,key} of Object.values(fields))text.textContent=t(key);
   run.textContent=t('calculate');save.textContent=t('exportCatalog');save.disabled=!values;
   status.dataset.state=state;
   status.textContent=state==='invalid'?t('invalid')+' · '+field+(field.startsWith('demo.n')?' · '+t('bounds'):''):t(state);
   output.replaceChildren();
   if(values)for(const id of quantities){
    const term=element('dt','label-'+id,output),number=element('dd',id,output);
    term.textContent=catalog.quantities[id].names[lang]+' · '+id+' ['+catalog.quantities[id].unit+']';
    number.textContent=new Intl.NumberFormat(lang,{maximumFractionDigits:8}).format(values[id]);
    number.dataset.value=values[id];
    number.dataset.unit=catalog.quantities[id].unit;
   }
  }
  function calculate(showResult=true){
   try{
    values=solve({...catalog.demo,nIncident:fields.nIncident.input.valueAsNumber,nExit:fields.nExit.input.valueAsNumber});
    state='ready';field='';
    if(showResult)select('results',true);
   }catch(error){state='invalid';field=error.message;values=null;select('inputs')}
   paint();
  }
  function apply(next){
   catalog=next;
   for(const id of Object.keys(fields))fields[id].input.value=catalog.demo[id];
   calculate(false);
   select('inputs');
  }
  nav.onkeydown=event=>{
   if(event.key!=='ArrowLeft'&&event.key!=='ArrowRight')return;
   event.preventDefault();
   select(event.key==='ArrowLeft'?'inputs':'results',true);
  };
  root.onkeydown=event=>{
   if(!event.ctrlKey||event.altKey||event.metaKey||event.shiftKey||event.key!=='Enter')return;
   event.preventDefault();
   event.stopPropagation();
   calculate();
  };
  langSelect.onchange=paint;
  file.onchange=async()=>{
   const selected=file.files[0];
   if(!selected)return;
   try{
    check(selected.size<=48000,'size');
    const raw=await selected.text();
    if(root.isConnected&&file.files[0]===selected)apply(read(raw));
   }catch(error){
    if(!root.isConnected||file.files[0]!==selected)return;
    state='invalid';field=error.message;values=null;
    paint();
   }
  };
  apply(catalog);
 }
 const api={title,read,solve,archive,mount};
 if(typeof module!=='undefined'&&module.exports)module.exports=api;
 else globalThis.StudyPanels=api;
})();
