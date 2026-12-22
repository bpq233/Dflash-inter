const byId = id => document.getElementById(id);
const colors = ["#59d3bb", "#82afff", "#efb76d", "#d994e4", "#a5c95e"];
const labels = {baseline:"未训练基线", train:"训练集", quick:"GSM8K 快速验证", val:"GSM8K 完整验证"};
const fmt = (value, places=3) => Number.isFinite(value) ? value.toFixed(places) : "—";
const fmtAccuracy = value => Number.isFinite(value) ? `${fmt(value * 100, 1)}%` : "—";
function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const total = Math.floor(Math.max(0, seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor(total / 60) % 60;
  return [hours, minutes, total % 60].map(value => String(value).padStart(2, "0")).join(":");
}
const chartContents = new Map();
const chartPointers = new Map();
const tooltips = new Map();
let data = {events: [], config: {}, cursor: 0};
let refreshNumber = 0;

function draw(id, series, options = {}, hoverOnly = false) {
  chartContents.set(id, [series, options]);
  const canvas = byId(id), ctx = canvas.getContext("2d"), ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  canvas.width = width * ratio; canvas.height = height * ratio;
  ctx.scale(ratio, ratio);
  if (!hoverOnly) byId(id+"-legend").replaceChildren(...series.map((line, i) => {
    const item = document.createElement("span");
    const latest = id === "accepted" && line.values.length ? " · " + fmt(line.values.at(-1)[1]) : "";
    item.textContent = "● " + line.name + latest;
    item.style.color = colors[i];
    return item;
  }));
  const points = series.flatMap(line => line.values);
  const left = 46, top = 10, right = width - 18, bottom = height - 23;
  const xMin = options.start ?? 0, xMax = Math.max(xMin + 1, options.end ?? Math.max(...points.map(p=>p[0])));
  const yMax = options.max ?? Math.max(.001, ...points.map(p=>p[1])) * 1.1;
  const x = value => left + (value-xMin)/(xMax-xMin)*(right-left);
  const y = value => bottom - value/yMax*(bottom-top);
  ctx.font = "11px system-ui";
  let previousStep;
  for (let i=0; i<=5; i++) {
    const value = yMax * i / 5, pos = y(value);
    ctx.strokeStyle = "#334459"; ctx.beginPath(); ctx.moveTo(left,pos); ctx.lineTo(right,pos); ctx.stroke();
    ctx.fillStyle = "#a6b4c5";
    const text = yMax < .01 && value ? value.toExponential(1) : Number(value.toPrecision(2)).toString();
    ctx.fillText(text, 2, pos+4);
    const step = Math.round(xMin + i*(xMax-xMin)/5);
    if (step !== previousStep) ctx.fillText(String(step), Math.min(right-12, x(step)), bottom+17);
    previousStep = step;
  }
  if (!points.length) {
    tooltips.get(id).hidden = true;
    ctx.fillStyle = "#a6b4c5";
    ctx.fillText("等待指标", left + 12, top + 20);
    return;
  }
  series.forEach((line,i) => {
    ctx.strokeStyle = ctx.fillStyle = colors[i]; ctx.lineWidth = 2;
    if (options.bar) {
      const barWidth = (right-left)/(xMax-xMin+1)*.68;
      for (const [a,b] of line.values) ctx.fillRect(x(a)-barWidth/2,y(b),barWidth,bottom-y(b));
      return;
    }
    ctx.beginPath();
    ctx.setLineDash(line.dashed ? [6,4] : []);
    line.values.forEach(([a,b],j) => j ? ctx.lineTo(x(a),y(b)) : ctx.moveTo(x(a),y(b)));
    ctx.stroke(); ctx.setLineDash([]);
    if (line.values.length <= width / 5) {
      for (const [a,b] of line.values) { ctx.beginPath(); ctx.arc(x(a),y(b),2.7,0,Math.PI*2); ctx.fill(); }
    }
  });
  const tooltip = tooltips.get(id);
  const pointer = chartPointers.get(id);
  if (!pointer || pointer.x < left - 8 || pointer.x > right + 8 || pointer.y > bottom + 12) {
    tooltip.hidden = true;
    return;
  }
  const closest = points.reduce((best, point) =>
    Math.abs(x(point[0]) - pointer.x) < Math.abs(x(best[0]) - pointer.x) ? point : best);
  const key = closest[0], anchor = x(key);
  ctx.beginPath();
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#92a9c4";
  ctx.setLineDash([3, 3]);
  ctx.moveTo(anchor, top);
  ctx.lineTo(anchor, bottom);
  ctx.stroke();
  ctx.setLineDash([]);
  const title = document.createElement("strong");
  title.textContent = (options.xLabel || "Step") + " " + key;
  const details = [title];
  series.forEach((line, i) => {
    const point = line.values.find(value => value[0] === key);
    if (!point) return;
    const value = point[1];
    const detail = document.createElement("span");
    const number = options.percent ? fmt(value * 100, 3) + "%" : String(value);
    detail.textContent = line.name + " · " + number;
    detail.style.color = colors[i];
    details.push(detail);
    if (!options.bar) {
      ctx.fillStyle = colors[i];
      ctx.beginPath();
      ctx.arc(anchor, y(value), 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
  });
  tooltip.replaceChildren(...details);
  tooltip.hidden = false;
  const xPos = Math.max(8, Math.min(anchor < width / 2 ? anchor + 28 : anchor - tooltip.offsetWidth + 4,
                                   canvas.parentElement.clientWidth - tooltip.offsetWidth - 8));
  const yPos = canvas.offsetTop + Math.max(0, Math.min(height - tooltip.offsetHeight,
                                                     pointer.y - tooltip.offsetHeight - 9));
  tooltip.style.left = xPos + "px";
  tooltip.style.top = yPos + "px";

}

const series = (name, events, key, dashed=false) =>
  ({name, values:events.filter(row=>Number.isFinite(row[key])).map(row=>[row.step,row[key]]), dashed});
const bins = (name, row, key, start) =>
  ({name, values:(row?.[key] || []).map((n,i)=>[i+start,n])});

function lineItems(id, rows) {
  byId(id).replaceChildren(...rows.map(text => {
    const line = document.createElement(id === "events" ? "li" : "p");
    line.textContent = text; return line;
  }));
}

function render() {
  const events = data.events, kind = type => events.filter(row => row.kind === type);
  const steps = [];
  for (const row of events) {
    if (row.kind === "resume") {
      while (steps.at(-1)?.step > row.step) steps.pop();
    } else if (row.kind === "train_step") {
      steps.push(row);
    }
  }
  const last = steps.at(-1), starts = kind("start"), start = starts.at(-1);
  const initial = starts.find(row => row.step === 0);
  // The first batch's losses and agreement are measured before the first optimizer update.
  const measurements = steps.map(row => row.step === 1 ? {...row, step: 0} : row);
  const learningRates = [...steps];
  if (initial) {
    const settings = data.config.training;
    const warmup = Math.max(1, Math.round(settings?.warmup_ratio * initial.total_steps));
    const rate = initial.learning_rate ?? settings?.learning_rate / warmup;
    if (Number.isFinite(rate)) learningRates.unshift({step: 0, learning_rate: rate});
  }
  const best = kind("best").at(-1), status = kind("status").at(-1);
  const maxOutput = data.config.speculative?.max_new_tokens;
  const block = data.config.speculative?.num_speculative_tokens ?? start?.num_speculative_tokens;
  const quickSamples = data.config.speculative?.quick_samples;
  const latestEvaluations = new Map();
  for (const row of events) {
    if (!labels[row.kind]) continue;
    const measuredBlock = row.num_speculative_tokens ?? row.per_position_match_rate?.length;
    if (block && measuredBlock && measuredBlock !== block) continue;
    if (Number.isFinite(row.max_new_tokens) && Number.isFinite(maxOutput) && row.max_new_tokens !== maxOutput) continue;
    if (row.kind === "quick" && Number.isFinite(quickSamples) && row.examples !== quickSamples) continue;
    const key = `${row.kind}:${row.step}`;
    latestEvaluations.delete(key);
    latestEvaluations.set(key, row);
  }
  const evaluations = [...latestEvaluations.values()];
  const evaluated = kind => evaluations.filter(row => row.kind === kind).sort((a, b) => a.step - b.step);
  const lastStatus = [...events].reverse().find(row => row.status);
  const statusText = statusNames[lastStatus?.status] || lastStatus?.status ||
    (evaluations.length ? "基线已记录" : "等待运行记录");
  byId("state").textContent = data.run ? data.run + " · " + statusText : statusText;
  byId("progress-value").textContent = last ? fmt(last.progress*100,last.progress>0 && last.progress<0.001 ? 3 : 1)+"%" : start ? "0.0%" : "—";
  byId("progress").value = last?.progress || 0;
  const origin = kind("warm_start").at(-1)?.source_step;
  const localStep = last?.step ?? start?.step ?? 0;
  const cumulative = Number.isFinite(origin) ? ` · 累计 Step ${(origin + localStep).toLocaleString()}` : "";
  byId("epoch").textContent = last || start
    ? `Epoch ${last?.epoch ?? 1}${start?.total_epochs ? "/" + start.total_epochs : ""} · Step ${localStep}/${start?.total_steps ?? "—"}${cumulative}`
    : "";
  updateClocks(last, start, status);
  byId("best").textContent = fmt(best?.avg_accepted_length);
  byId("checkpoint").textContent = best?.checkpoint || kind("checkpoint").at(-1)?.checkpoint || "等待 Checkpoint";
  const adapterConfig = data.config.adapter || {};
  const dflash = adapterConfig.type === "DFlash";
  const heading = (id, text) => { byId(id).closest("article").querySelector("h2").textContent = text; };
  heading("adapter", dflash ? "草稿模型" : "Adapter");
  heading("teacher", dflash ? "随机锚点连续命中长度" : "Teacher-forced 接受长度");
  heading("accepted", dflash ? "完整 8B 严格校验 · 平均接受长度" : "真实平均接受长度");
  byId("sub").closest("article").hidden = dflash;
  const adapterLabel = adapterConfig.type === "transformer"
    ? `${adapterConfig.num_layers || 1} 层 Transformer Adapter`
    : adapterConfig.ffn_intermediate_size ? "CATS + SwiGLU FFN" : start?.adapter || "—";
  byId("adapter").textContent = block ? `${adapterLabel} · 每轮 ${block} Token` : adapterLabel;
  const trajectory = kind("trajectories").at(-1);
  const mixed = kind("mixed_responses").at(-1);
  const generationSpeed = mixed || kind("trajectories").findLast(row => Number.isFinite(row.output_tokens_per_second));
  const live = data.generation;
  const cached = live?.cached ?? trajectory?.generated;
  const totalAnswers = live?.total ?? trajectory?.total;
  const generationProgress = byId("generation-progress");
  const progressTarget = live?.planned ?? totalAnswers;
  generationProgress.hidden = !progressTarget;
  generationProgress.value = progressTarget ? (live?.planned ? live.completed : cached) / progressTarget : 0;
  generationProgress.setAttribute("aria-label", live?.planned ? "本段回答生成进度" : "累计回答缓存进度");
  const outputRate = live ? live.output_tokens_per_second : generationSpeed?.output_tokens_per_second;
  byId("generation-throughput").textContent = Number.isFinite(outputRate) ? `${fmt(outputRate,0)} Token/s` : "—";
  const generationDetails = [];
  if (mixed) {
    generationDetails.push(`最近一批 · Qwen3 ${mixed.target_samples} 道 · Draft ${mixed.draft_samples} 道`);
  } else if (live) {
    generationDetails.push(`本段 ${live.completed.toLocaleString()}${live.planned ? "/" + live.planned.toLocaleString() : ""} 道`);
    if (live.completed === live.planned) generationDetails.push("回答已齐");
    else if (live.reporting_workers < live.total_workers) generationDetails.push(`${live.reporting_workers}/${live.total_workers} 卡已上报`);
    else generationDetails.push("最近已完成批次");
  } else if (lastStatus?.status === "generating_vllm") {
    byId("generation-throughput").textContent = "—";
    generationDetails.push("等待本段首批完成");
  } else if (generationSpeed) {
    generationDetails.push("上一段平均");
  }
  byId("generation-throughput-detail").textContent = generationDetails.join(" · ");
  byId("generation-cached").textContent = Number.isFinite(cached) && Number.isFinite(totalAnswers)
    ? `Qwen3 缓存 ${cached.toLocaleString()}/${totalAnswers.toLocaleString()} 道` : "";
  byId("train-throughput").textContent = last ? `${fmt(last.tokens_per_second,0)} Token/s` : "—";
  byId("train-throughput-detail").textContent = last
    ? `Step ${last.step.toLocaleString()} · ${fmt(last.samples_per_second,2)} 样本/s${mixed ? " · 含 Draft 生成" : ""}` : "等待训练记录";
  byId("params").textContent = start ? `${start.adapter_params.toLocaleString()} 个可训练参数 · ${start.world_size} 卡 · Batch ${start.batch_size}` : "";
  byId("generation-throughput").previousElementSibling.textContent = dflash ? "遮罩预测吞吐量" : "回答生成吞吐量";
  if (dflash && last) {
    byId("generation-throughput").textContent = fmt(last.masked_tokens_per_second,0) + " Token/s";
    byId("generation-throughput-detail").textContent = "按采样次数统计，重复锚点合并计算";
  }
  const end = Math.max(last?.step ?? 0, ...evaluations.map(row=>row.step), 1);
  const baseline = evaluated("baseline").at(-1);
  const comparison = ["train","val","quick"].map(k=>series(labels[k],evaluated(k),"avg_accepted_length",k==="quick"));
  if (baseline) comparison.push({name:labels.baseline,values:baseline?[[0,baseline.avg_accepted_length],[end,baseline.avg_accepted_length]]:[],dashed:true});
  draw("accepted", comparison, {end});
  draw("loss",[series(dflash ? "位置加权交叉熵" : "总 Loss",measurements,"loss")],{end});
  const byBlock = new Map();
  for (const row of measurements) {
    const width = row.num_speculative_tokens ?? initial?.num_speculative_tokens ?? 15;
    if (!byBlock.has(width)) byBlock.set(width, []);
    byBlock.get(width).push(row);
  }
  draw("teacher",Array.from(byBlock, ([width, rows]) =>
    series(dflash ? "随机锚点 · 15 个遮罩位置" : `Teacher-forced · ${width} Token`, rows, "teacher_forced_accepted_length")),{end});
  const objectives = [["KL 蒸馏","kd_loss","kd_weight"],["Target Top-1 交叉熵","ce_loss","ce_weight"],
    ["隐藏状态对齐","hidden_loss","hidden_weight"],["接受长度代理","acceptance_loss","acceptance_weight"]];
  const lossCurves = objectives.filter(([, , weight]) => data.config.loss?.[weight] !== 0)
    .map(([name, key]) => series(name, measurements, key));
  lossCurves.push(series("GSM8K 验证 KL", evaluated("val"), "kl_target_to_draft"));
  draw("sub", lossCurves, {end});
  draw("rates",[series("训练 Top-1",measurements,"top1_agreement"),series("GSM8K Top-1",evaluated("val"),"top1_agreement"),
    series("GSM8K 首 Token",evaluated("val"),"first_token_acceptance_rate"),
    series(`GSM8K ${block ?? ""} Token 全部接受`,evaluated("val"),"full_block_acceptance_rate")],{end,max:1,percent:true});
  draw("lr",[series("学习率",learningRates,"learning_rate")],{end});
  const select = byId("evaluation"), selected = select.value;
  select.replaceChildren(...evaluations.map((row,i)=>new Option(`Step ${row.step} · ${labels[row.kind]}`,i)));
  if (evaluations.length) select.value = selected !== "" && Number(selected)<evaluations.length ? selected : String(evaluations.length-1);
  const selection = evaluations[Number(select.value)];
  const width = selection?.per_position_match_rate?.length ?? block;
  draw("hist",[bins("轮数",selection,"acceptance_histogram",0)],{end:width,bar:true,xLabel:"接受长度"});
  draw("position",[...(dflash ? [] : [bins("位置匹配率",selection,"per_position_match_rate",1)]),
    bins("连续前缀率",selection,"per_position_prefix_rate",1)],{start:1,max:1,percent:true,xLabel:"草稿位置"});
  draw("reject",[bins("首拒轮数",selection,"first_rejection_histogram",1)],{start:1,end:width,bar:true,xLabel:"首次拒绝位置"});
  lineItems("hardware",(last?.hardware || start?.hardware || []).map(gpu =>
    `GPU ${gpu.index} ${gpu.name} · ${gpu.utilization}% · ${gpu.memory_mib} / ${gpu.total_mib} MiB`));
  lineItems("speed",last ? [
    `Step ${fmt(last.step_seconds)} s · Target ${fmt(last.target_forward_seconds)} s · Adapter 和 Loss ${fmt(last.adapter_forward_seconds)} s`,
    `Backward ${fmt(last.backward_seconds)} s · Optimizer ${fmt(last.optimizer_seconds)} s · 梯度范数 ${fmt(last.gradient_norm)}`] : []);
  if (dflash && last) lineItems("speed", [
    `Step ${fmt(last.step_seconds)} s · 梯度范数 ${fmt(last.gradient_norm)} · 每条回答采样 ${last.anchors_per_sequence} 次`,
    kind("resume").at(-1)?.schedule === "two_stage"
      ? "GPU 0 提取特征、训练 DFlash 第 1 层并计算损失，GPU 1 训练后 4 层。"
      : "GPU 0 提取冻结的 Qwen3 特征并计算输出，GPU 1 更新 DFlash。"
  ]);
  if (Number.isFinite(generationSpeed?.engine_setup_seconds)) {
    const setup = document.createElement("p");
    setup.textContent = `vLLM ${generationSpeed.engine_cold_start ? "启动" : "唤醒"} ${fmt(generationSpeed.engine_setup_seconds,1)} s · 休眠 ${fmt(generationSpeed.engine_sleep_seconds,1)} s`;
    byId("speed").append(setup);
  }
  const targetLimit = data.config.speculative?.target_only_max_new_tokens;
  const targetScores = kind("target_accuracy").filter(row => row.max_new_tokens === targetLimit);
  const columns = byId("target-accuracy-heading").parentElement.children;
  for (const [i, label] of (dflash ? ["提交长度","首 Token 接受率","轮数"] : ["KL","Draft 准确率","贪心一致率"]).entries()) {
    columns[[3,4,6][i]].textContent = label;
  }
  byId("target-accuracy-heading").hidden = !targetLimit;
  byId("eval-table").replaceChildren(...evaluations.slice().reverse().map(row=>{
    const tr = document.createElement("tr");
    const scores = [fmtAccuracy(row.draft_only_gsm8k_accuracy)];
    if (targetLimit) {
      const cached = targetScores.findLast(score => score.examples?.[row.kind] === row.examples);
      const targetScore = row.target_only_max_new_tokens === targetLimit
        ? row.target_only_gsm8k_accuracy : cached?.accuracy?.[row.kind];
      scores.push(fmtAccuracy(targetScore));
    }
    const extra = dflash ? [fmt(row.avg_committed_length), fmtAccuracy(row.first_token_acceptance_rate), row.rounds]
      : [fmt(row.kl_target_to_draft), ...scores,fmt(row.greedy_agreement,2)];
    [row.step,labels[row.kind],fmt(row.avg_accepted_length),...extra]
      .forEach(text=>{ const td=document.createElement("td");td.textContent=text;tr.append(td); }); return tr;
  }));
  lineItems("events",events.slice(-24).reverse().map(row=>{
    const time = new Date(row.time*1000).toLocaleTimeString("zh-CN",{hour12:false,timeZone:"Asia/Shanghai"});
    const detail = row.kind === "resume" && row.anchors_per_sequence
      ? `每条回答锚点 ${row.old_anchors} → ${row.anchors_per_sequence}`
      : row.error_type || statusNames[row.status] || row.status || row.checkpoint || (row.kind==="train_step" ? "Loss "+fmt(row.loss) : "");
    return `${time} · Step ${row.step} · ${labels[row.kind] || row.kind} ${detail}`;
  }));
  byId("config").textContent = JSON.stringify(data.config,null,2);
}

const statusNames = {
  waiting_for_gpus:"等待两张 3090 空闲", benchmarking_pipeline:"双卡性能和梯度对照", preparing_training_data:"准备训练数据", loading_model:"加载模型", training:"训练中", resuming:"恢复训练断点", generating_trajectories:"Qwen3 生成训练回答",
  generating_draft:"Draft 生成混合训练回答",
  preparing_validation:"生成验证对照",
  generating_vllm:"vLLM + CUDA Graph 生成回答", waiting_for_trajectories:"阶段已保存，准备生成回答", evaluating_train:"评估训练样本",
  evaluating_quick:"快速验证", evaluating_val:"完整验证", evaluating_long:"2,048 Token 长测",
  evaluating_benchmark:"对比解码性能", completed:"已完成", stopped:"已停止", failed:"训练失败"
};

function updateClocks(last, start, status) {
  const stopped = status && ["completed","stopped","failed","waiting_for_gpus"].includes(status.status);
  const age = last ? Math.max(0, Date.now() / 1000 - last.time) : 0;
  const seconds = stopped ? status.elapsed_seconds ?? last?.elapsed_seconds
    : last ? last.elapsed_seconds + age : start ? Date.now() / 1000 - start.time : null;
  byId("elapsed").textContent = duration(seconds);
  const eta = status?.status === "completed" ? 0 : last?.eta_seconds;
  byId("eta").textContent = "预计剩余 " + duration(eta);
}

async function refresh() {
  const request = ++refreshNumber;
  try {
    const runs = await (await fetch("/api/runs")).json();
    if (request !== refreshNumber) return;
    const linkedRun = new URLSearchParams(window.location.search).get("run");
    const select = byId("run"), pinned = linkedRun ?? localStorage.getItem("run") ?? "";
    select.replaceChildren(new Option("跟随最新实验",""), ...runs.map(run=>new Option(run,run)));
    if (!runs.length) {
      data = {events: [], config: {}, cursor: 0};
      render();
      return;
    }
    select.value = runs.includes(pinned) ? pinned : "";
    const run = select.value || runs.at(-1);
    const sameRun = run === data.run;
    const cursor = sameRun ? data.cursor : 0;
    const response = await fetch("/api/events?run="+encodeURIComponent(run)+"&after="+cursor);
    if (!response.ok) throw new Error("Unable to read training events");
    const update = await response.json();
    if (request !== refreshNumber) return;
    if (!sameRun || update.reset) byId("evaluation").replaceChildren();
    const events = sameRun && !update.reset ? data.events.concat(update.events) : update.events;
    data = {...update, events, run};
    render();
  } catch (error) {
    if (request === refreshNumber) byId("state").textContent = "读取监控数据失败，等待重连";
  }
}

for (const canvas of document.querySelectorAll("canvas")) {
  const id = canvas.id;
  const tooltip = document.createElement("div");
  tooltip.className = "chart-tooltip";
  tooltip.setAttribute("role","tooltip");
  tooltip.hidden = true;
  canvas.after(tooltip);
  tooltips.set(id, tooltip);
  let frame = 0;
  const schedule = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      const content = chartContents.get(id);
      if (content) draw(id, ...content, true);
    });
  };
  canvas.addEventListener("pointermove", event => {
    const bounds = canvas.getBoundingClientRect();
    chartPointers.set(id, {x:event.clientX-bounds.left, y:event.clientY-bounds.top});
    schedule();
  });
  canvas.addEventListener("pointerleave", () => {
    chartPointers.delete(id);
    schedule();
  });
}

byId("run").addEventListener("change", e => {
  const run = e.target.value;
  localStorage.setItem("run", run);
  const url = new URL(window.location.href);
  if (run) url.searchParams.set("run", run);
  else url.searchParams.delete("run");
  window.history.replaceState(null, "", url);
  byId("evaluation").replaceChildren();
  refresh();
});
byId("evaluation").addEventListener("change",render);
window.addEventListener("resize",render);
refresh();
setInterval(refresh,3000);
setInterval(() => {
  const latest = kind => data.events.findLast(event => event.kind === kind);
  updateClocks(latest("train_step"), latest("start"), latest("status"));
},1000);
