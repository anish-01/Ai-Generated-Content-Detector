// Fill the required course deck in place, preserving its fifteen-slide layout.
// RUNTIME_NODE_MODULES and PRESENTATIONS_SKILL_DIR point to the bundled runtime.
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';

const here=path.dirname(fileURLToPath(import.meta.url));
const root=path.dirname(here);
const modules=process.env.RUNTIME_NODE_MODULES;
const skill=process.env.PRESENTATIONS_SKILL_DIR;
if(!modules||!skill) throw new Error('Set RUNTIME_NODE_MODULES and PRESENTATIONS_SKILL_DIR to the bundled runtime paths.');
const require=createRequire(path.join(modules,'package.json'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {makeSpeakerNotesParagraphs,finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const source=path.join(root,'Final_Presentation_Template.pptx');
const work=path.join(here,'.build');
const out=path.join(here,'output');
const previews=path.join(here,'final-preview');
await Promise.all([work,out,previews].map(p=>fs.mkdir(p,{recursive:true})));
const p=await PresentationFile.importPptx(await FileBlob.load(source));
if(p.slides.items.length!==15) throw new Error('Course template must contain exactly fifteen slides.');
const narration=JSON.parse(await fs.readFile(path.join(here,'narration.json'),'utf8'));
const assets=path.join(here,'assets');

function set(index,oldText,newText) {
  const s=p.slides.getItem(index);
  const shapes=s.shapes.items.filter(x=>x.text.toString()===oldText);
  if(shapes.length!==1) throw new Error(`Expected one target on slide ${index+1}: ${oldText}`);
  shapes[0].text.replace(oldText,newText);
  return shapes[0];
}
async function image(index,asset,frame,alt) {
  const bytes=await fs.readFile(path.join(assets,asset));
  const contentType=/\.png$/i.test(asset)?'image/png':'image/jpeg';
  p.slides.getItem(index).images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType,fit:'contain',position:frame,alt});
}
function text(index,name,content,frame,size=23,bold=false,color='#24352F') {
  const s=p.slides.getItem(index).shapes.add({name,geometry:'textbox',position:frame,text:{text:content}});
  s.text.style={fontFamily:'Arial',fontSize:`${Math.round(size*.75*2)/2}pt`,color,bold};
  return s;
}
function cells(index,values) {
  const table=p.slides.getItem(index).tables.items[0];
  values.forEach((row,r)=>row.forEach((value,c)=>table.cells.set(r,c,value)));
  return table;
}
for(let i=0;i<15;i++) {
  if(i>0) set(i,'[Project short title]','AI Content Detector');
  const slide=p.slides.getItem(i);
  slide.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[narration[i].script],sources:narration[i].sources});
}

set(0,'[Project title]','AI-Generated Content Detector');
set(0,'[One sentence describing your project]','Comparing ResNet-50 and frozen CLIP for image detection');
set(0,'[Student names and team]\n[Course and section]   [Date]','Esemfon Edet Edet, Anish Jaiswal, Mark Oluoni, Shailesh Yadav\nGroup 10, CSCE 4201, UNT   December 7, 2026');

set(1,'[What needs to be solved, and for whom?]','Help viewers and moderators assess unfamiliar image origins.');
set(1,'[What happens when the problem remains unsolved?]','Missed fakes spread misleading content. False accusations harm creators.');
set(1,'[One motivating example, image, or input/output pair]','');
await image(1,'motivation_real.JPEG',{left:684,top:198,width:248,height:290},'Real ImageNet photograph from the Midjourney holdout');
await image(1,'motivation_fake.png',{left:950,top:198,width:248,height:290},'Generated Midjourney image from the held-out generator');
text(1,'Real example label','REAL dataset label',{left:688,top:505,width:240,height:44},21,false,'#557367');
text(1,'Fake example label','GENERATED label',{left:956,top:505,width:240,height:44},21,false,'#557367');

set(2,'[How is this task commonly addressed?] [1]','Fine-tune a CNN to learn generation artifacts. [1]');
set(2,'[The concept your audience needs to know]','Transfer learning and frozen image embeddings. [2]');
set(2,'[What limitation or question motivates your work?]','Will detection transfer to new generators and processed images?');
set(2,'[What you built, compared, or tested]','Compare two models, audit leakage, test distortions and build an app.');

set(3,'[Our project aims to …]','Compare accuracy, generalization and robustness');
set(3,'[Input] and [expected output]','Image file; estimated probability of the generated class.');
set(3,'[Metric, target, or comparison]','Shared test cases; accuracy and ROC-AUC; processing-related drops.');
set(3,'Scope: [What this project covers and the main boundary]','Scope: image detection and experimental frame aggregation; no video benchmark accuracy claim.');

set(4,'[Dataset/environment, version, count, citation]','CIFAKE: 120,000 images.\nGenImage subset: 1,500 images. [3,4]');
set(4,'[Preprocessing and held-out evaluation design]','70/15/15 train/validation/test. Group duplicates; hold out Midjourney.');
set(4,'[Representative input]\n\n[Expected output or label]','');
await image(4,'data_example.jpg',{left:830,top:208,width:224,height:224},'A 32-pixel CIFAKE generated image displayed enlarged');
text(4,'Dataset example label','CIFAKE example, enlarged\nExpected label: generated',{left:710,top:467,width:466,height:64},23,false,'#557367');
set(4,'Coverage or constraint: [A relevant limitation of the data]','Coverage: CIFAKE contributes 99.2% of the in-distribution test set.');

set(5,'[Insert a labeled workflow or architecture diagram]\n\n[Input, processing steps, AI component, output]','');
const nodes=[['1. Decode','Image or video frame'],['2. Preprocess','224 × 224, normalize'],['3. Detector','ResNet-50 or CLIP'],['4. Output','Estimated P(fake)']];
nodes.forEach((n,i)=>{
  const left=88+i*282;
  const sh=p.slides.getItem(5).shapes.add({name:'Workflow step',geometry:'rect',position:{left,top:216,width:252,height:142},fill:'#FFFFFF',line:{style:'solid',fill:'#BCE2CE',width:1}});
  sh.text=n.join('\n'); sh.text.style={fontFamily:'Arial',fontSize:'19pt',color:'#18362D',alignment:'center'};
});
text(5,'Video branch','Video: sample frames, reuse the image detector, then apply mean or top-k pooling.',{left:97,top:398,width:1085,height:55},23,false,'#557367');
set(5,'[Method or model and its role]','ResNet learns end to end. CLIP uses a frozen encoder and linear head.');
set(5,'[Why this choice fits the task]','Compare task-specific adaptation with transferable visual features.');

set(6,'[Language, libraries, hardware, model/API versions]','Local: Python 3.14, PyTorch 2.15, FastAPI, Apple MPS. Original ResNet training: Kaggle GPU.');
set(6,'[Training, prompt, retrieval, or search settings]','ResNet: 3 epochs, batch 32, AdamW, learning rate 1e−4.');
set(6,'[Screenshot or short pseudocode showing your contribution]','Decode and validate file\nApply evaluation transform\nRun detector in inference mode\nReturn P(fake) and limitations');
set(6,'Challenge and solution: [One concrete example]','Checkpoint unavailable: report the error explicitly and recreate weights separately.');

cells(7,[
  ['Decision','Evaluation plan'],
  ['Comparison','Fine-tuned ResNet-50 versus frozen CLIP + linear probe'],
  ['Metrics','Accuracy (%) and ROC-AUC, higher is better; accuracy drop (pp), lower is better'],
  ['Test protocol','18,148 clean images; same 500-image holdout; 2,000 matched robustness images'],
  ['Fair comparison','Identical inputs and label order; validation-only selection; saved predictions'],
]);

set(8,'[The main finding supported by your measurements]','ResNet leads clean and holdout accuracy; both lose on unseen images');
cells(8,[
  ['Method','Clean accuracy\n(%)','Holdout accuracy\n(%)','Holdout run\n(seconds)'],
  ['ResNet-50','98.15','71.80','50'],
  ['CLIP + linear','95.34','64.40','61'],
  ['ResNet minus CLIP','+2.80 pp','+7.40 pp','−11'],
]);
set(8,'Test size: [n]     Repeats or variability: [details]\nInterpretation: [What this result means for your objective]','Clean n = 18,148; holdout n = 500; single recorded runs.\nBoth models weaken on the unseen generator. Runtime is not a throughput benchmark.');

const s10=p.slides.getItem(9);
// The source uses the same prompt in both columns; retain their source order.
const exampleDescriptions=s10.shapes.items.filter(x=>x.text.toString()==='[Input, expected output, and actual output]');
exampleDescriptions[0].text.replace('[Input, expected output, and actual output]','ResNet benchmark: Midjourney fake.\nPredicted generated, P(fake) = 85.74%.');
exampleDescriptions[1].text.replace('[Input, expected output, and actual output]','ResNet benchmark: Midjourney fake.\nPredicted real, P(fake) = 5.90%.');
const evidence=s10.shapes.items.filter(x=>x.text.toString()==='[Evidence or example]');
evidence.forEach(x=>x.text.replace('[Evidence or example]',''));
await image(9,'benchmark_success.png',{left:228,top:340,width:210,height:160},'Generated Midjourney image correctly flagged by the recorded ResNet benchmark');
await image(9,'benchmark_failure.png',{left:845,top:340,width:210,height:160},'Generated Midjourney image missed by the recorded ResNet benchmark');
set(9,'Lesson: [What these examples or a component test reveal]','Lesson: a low score can miss generated content; processing can also shift scores.');

set(10,'[Insert a screen recording, screenshot sequence,\nor representative experiment]','');
const appShot=path.join(assets,'app-demo.png');
try {
  await fs.access(appShot);
  await image(10,'app-demo.png',{left:82,top:183,width:1116,height:310},'Verified app upload and result screenshot');
} catch {
  text(10,'Representative experiment','1. Check model readiness\n2. Upload an image and inspect its score\n3. Reject an invalid file\n4. Compare video mean and top-k aggregation',{left:130,top:205,width:1020,height:245},29,false,'#18362D');
}
set(10,'Input: [What the system receives]\nResult: [What the viewer should observe and why it matters]','Input: an image or a short video.\nResult: a model score with limitations, or a clear validation/availability error.');

set(11,'[Where the method or evaluation is incomplete]','Limited sources, one unseen generator and no video benchmark.');
set(11,'[Who could be affected, and how?]','False accusations can harm creators. Missed fakes can mislead viewers.');
set(11,'[What you did and how you checked it]','Audit leakage and errors; disclose limits; never silently fabricate a score.');
set(11,'[Where more testing or human review is needed]','No demographic fairness claim. Check provenance and independent evidence.');

const contributions=p.slides.getItem(12).tables.items[0];
contributions.insertRows({index:4,count:1});
const rows=[
  ['Team member','Work area recorded in the project tracker'],
  ['Anish Jaiswal','Data pipeline, CLIP training, cross-generator and robustness analysis'],
  ['Esemfon Edet Edet','ResNet training, evaluation and subgroup audit'],
  ['Mark Oluoni','Model comparison, video/presentation coordination'],
  ['Shailesh Yadav','Upload app, integration, ethics and final Codex-assisted preparation'],
];
rows.forEach((r,i)=>r.forEach((v,j)=>{contributions.cells.set(i,j,v);if(i>0) contributions.getCell(i,j).text.style={fontFamily:'Arial',fontSize:'16pt',color:'#24352F'};}));
for(let c=0;c<2;c++) contributions.getCell(0,c).text.style={fontFamily:'Arial',fontSize:'17.5pt',bold:true,color:'#FFFFFF'};
contributions.rows.forEach(r=>r.height=56);
set(12,'Code and reproduction: [Link or submitted package]\nExternal code, models, and AI tools: [Brief disclosure]','Code: github.com/anish-01/Ai-Generated-Content-Detector\nExternal: PyTorch, OpenCLIP, CIFAKE and GenImage.\nAI tools: OpenAI Codex assisted coding, tests, writing and slides.');

set(13,'[One sentence answering your project objective]','Detection is useful, but performance depends on source and processing');
set(13,'[The result that supports your conclusion]','ResNet leads on clean and held-out images. CLIP better tolerates resizing/crops.');
set(13,'[A specific experiment or improvement]','Test more generators and combined distortions; validate video aggregation.');
set(13,'[Thank you]','Thank you');

set(14,'[1] [Author(s). Title. Venue or publisher, year. DOI or URL.]\n\n[2] [Dataset creator. Dataset and version. Repository, year. URL.]\n\n[3] [Model or software author. Name and version. Documentation or paper. URL.]\n\n[4] [Additional source or adapted visual credit.]',
  '[1] Wang et al. CNN-Generated Images Are Surprisingly Easy to Spot… for Now. CVPR, 2020. arXiv:1912.11035.\n[2] Ojha, Li and Lee. Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR, 2023. arXiv:2302.10174.\n[3] Bird and Lotfi. CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. IEEE Access, 2024. arXiv:2303.14126.\n[4] Zhu et al. GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. NeurIPS, 2023. arXiv:2306.08571.\n[5] He et al. Deep Residual Learning for Image Recognition. CVPR, 2016. arXiv:1512.03385.\n[6] Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021. arXiv:2103.00020.');

const content=await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.name','elements.text','elements.kind','elements.position','notes.text']});
await fs.writeFile(path.join(work,'final-inspect.ndjson'),content.ndjson);
for(let i=0;i<15;i++) {
  const image=await p.export({slide:p.slides.getItem(i),format:'png',scale:1});
  await fs.writeFile(path.join(previews,`slide-${i+1}.png`),new Uint8Array(await image.arrayBuffer()));
}
const candidate=path.join(work,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
if(process.env.SKIP_FINALIZER==='1') {console.log(candidate);process.exit(0);}
const finalPath=path.join(out,process.env.FINAL_PRESENTATION_NAME||'AI_Content_Detector_Final_Presentation.pptx');
const sourceHash=createHash('sha256').update(await fs.readFile(source)).digest('hex');
const result=await finalizePresentation({
  workspaceDir:here,candidatePath:candidate,finalPath,
  pythonExecutable:process.env.RUNTIME_PYTHON,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  sourceTemplatePath:source,approvedFixedTemplateSlideCount:15,
  requiredNativeTableOwnerSlides:[8,9,13],requiredNativeChartOwnerSlides:[],
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--require-native-table-slide','8','--require-native-table-slide','9','--require-native-table-slide','13'],
  fontPolicy:{basis:'reference',families:['Arial'],referencePath:source,referenceSha256:sourceHash},
  verifyArtifactToolImport:true,receiptPath:path.join(work,`${path.basename(finalPath)}.validation.json`),
});
console.log(JSON.stringify(result,null,2));
