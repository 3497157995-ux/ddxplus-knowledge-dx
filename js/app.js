/*
 * app.js — 把数据、两种模型和界面接起来。
 *
 * 页面状态只有一份：state.evidence 是当前证据字典。
 * 任何一次点击 → 重新推理（毫秒级）→ 更新结论、后验、解释与网络图。
 * 不依赖后端，也不调用任何机器学习库。
 */
(function () {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const SVG_NS = 'http://www.w3.org/2000/svg';

  const DISEASE_COLORS = {
    urti: '#0d9488',
    bron: '#2563eb',
    pneu: '#e11d48',
    flu: '#d97706',
    sinu: '#7c3aed',
  };

  const state = {
    data: null,
    bn: null,
    tree: null,
    unpruned: null,
    treeSize: null,
    prior: {},
    evidence: {},
    currentCase: null,
    showGold: true,
    params: { alpha: 1, maxDepth: 4, minLeaf: 8 },
    result: null,
    eval: null,
    explain: 've',
    view: 'diagnosis',
    posteriorRows: new Map(),
    networkNodes: new Map(),
    networkEdges: new Map(),
  };

  let retrainTimer = null;

  /* ------------------------------------------------------------------ *
   * 小工具
   * ------------------------------------------------------------------ */
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function svgElement(tag, attrs = {}, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function labelName(key) {
    return state.data.labelName[key] || key;
  }

  function featureName(key) {
    return state.data.featureName[key] || key;
  }

  function valueLabel(value) {
    if (value === 1 || value === '1') return '是';
    if (value === 0 || value === '0') return '否';
    if (value === null || value === undefined || value === '') return '未知';
    return String(value);
  }

  function pct(probability, digits = 1) {
    if (!Number.isFinite(probability)) return '—';
    if (probability >= 0.9995) return '>99.9%';
    if (probability > 0 && probability < 0.0005) return '<0.1%';
    return (probability * 100).toFixed(digits) + '%';
  }

  function pointPct(probability) {
    return (probability * 100).toFixed(1) + ' 个百分点';
  }

  // 叶节点置信度是训练频率，1 就是“叶内全部同类”，直接显示 100%。
  function confidenceLabel(probability) {
    if (probability >= 1 - 1e-12) return '100%';
    return pct(probability);
  }

  function formatZ(z) {
    if (!Number.isFinite(z)) return '—';
    if (z >= 0.001) return z.toFixed(4);
    return z.toExponential(2);
  }

  function formatMs(ms) {
    if (ms < 1) return ms.toFixed(2) + ' ms';
    if (ms < 20) return ms.toFixed(1) + ' ms';
    return Math.round(ms) + ' ms';
  }

  function binaryEvidenceFrom(evidence) {
    const out = {};
    for (const key of state.data.binaryFeatures) {
      if (key in evidence) out[key] = evidence[key];
    }
    return out;
  }

  function observedCount() {
    return state.data.binaryFeatures.reduce(
      (count, key) => count + (key in state.evidence ? 1 : 0),
      0
    );
  }

  function scopeLabel(scope) {
    if (!scope.length) return '常量因子';
    return scope.map((key) => (key === 'Disease' ? 'Disease' : featureName(key))).join(' × ');
  }

  /* ------------------------------------------------------------------ *
   * 初始化界面骨架
   * ------------------------------------------------------------------ */
  function buildCaseSelect() {
    const select = $('#caseSelect');
    select.append(new Option('手工病例（不载入）', ''));
    const fragment = document.createDocumentFragment();
    state.data.test.forEach((row, index) => {
      fragment.append(new Option(row.id, String(index)));
    });
    select.append(fragment);
  }

  function buildFeatureGrid() {
    const grid = $('#featureGrid');
    const fragment = document.createDocumentFragment();
    for (const feature of state.data.features) {
      const chip = element('button', 'feat-chip' + (feature.type === 'risk' ? ' is-risk' : ''));
      chip.type = 'button';
      chip.dataset.feature = feature.k;
      chip.dataset.state = 'unknown';
      chip.title = `${feature.n}（${feature.type === 'risk' ? '风险因素' : '症状'}）`;
      chip.append(element('span', 'name', feature.n));
      chip.append(element('span', 'state', '未知'));
      fragment.append(chip);
    }
    grid.append(fragment);
  }

  function buildPosteriorRows() {
    const container = $('#posteriorBars');
    const fragment = document.createDocumentFragment();
    for (const disease of state.data.diseases) {
      const row = element('div', 'posterior-row');
      row.dataset.label = disease.k;
      row.style.setProperty('--bar-color', DISEASE_COLORS[disease.k] || '#0f766e');

      const name = element('span', 'posterior-name');
      name.append(element('i'));
      name.append(document.createTextNode(disease.n));

      const track = element('span', 'posterior-track');
      const fill = element('i', 'posterior-fill');
      const prior = element('i', 'posterior-prior');
      track.append(fill, prior);

      const pctNode = element('span', 'posterior-pct', '—');
      row.append(name, track, pctNode);
      state.posteriorRows.set(disease.k, { row, fill, prior, pct: pctNode, track });
      fragment.append(row);
    }
    container.append(fragment);
  }

  function buildNetwork() {
    const svg = $('#networkSvg');
    svg.textContent = '';

    const defs = svgElement('defs');
    const gradient = svgElement('linearGradient', { id: 'diseaseGrad', x1: '0', y1: '0', x2: '1', y2: '1' });
    gradient.append(svgElement('stop', { offset: '0%', 'stop-color': '#0f766e' }));
    gradient.append(svgElement('stop', { offset: '100%', 'stop-color': '#0b3b3a' }));
    defs.append(gradient);
    svg.append(defs);

    const cx = 600;
    const cy = 218;
    const rx = 500;
    const ry = 156;
    const features = state.data.features;
    const positions = new Map();

    // 上弧 8 个、下弧 8 个；标签从左到右排布，避免互相压住。
    features.forEach((feature, index) => {
      let angle;
      if (index < 8) {
        angle = Math.PI + ((index + 0.5) * Math.PI) / 8;
      } else {
        angle = Math.PI - ((index - 8 + 0.5) * Math.PI) / 8;
      }
      positions.set(feature.k, {
        x: cx + rx * Math.cos(angle),
        y: cy + ry * Math.sin(angle),
      });
    });

    // 先画边，后画节点，保证线在圆角矩形下面。
    for (const feature of features) {
      const pos = positions.get(feature.k);
      const dx = pos.x - cx;
      const dy = pos.y - cy;
      const length = Math.hypot(dx, dy) || 1;
      const midX = (cx + pos.x) / 2 - (dy / length) * 22;
      const midY = (cy + pos.y) / 2 + (dx / length) * 22;
      const edge = svgElement('path', {
        class: 'net-edge unknown',
        d: `M ${cx} ${cy} Q ${midX} ${midY} ${pos.x} ${pos.y}`,
        'data-edge': feature.k,
      });
      state.networkEdges.set(feature.k, edge);
      svg.append(edge);
    }

    const diseaseGroup = svgElement('g', { class: 'net-node disease' });
    diseaseGroup.append(
      svgElement('rect', { x: cx - 92, y: cy - 34, width: 184, height: 68, rx: 17 })
    );
    diseaseGroup.append(
      svgElement('text', { class: 'net-name', x: cx, y: cy - 5, 'text-anchor': 'middle' }, '疾病类别')
    );
    diseaseGroup.append(
      svgElement(
        'text',
        { class: 'net-state', x: cx, y: cy + 13, 'text-anchor': 'middle' },
        'Disease · 5 类互斥'
      )
    );
    diseaseGroup.append(
      svgElement(
        'text',
        { class: 'net-state', x: cx, y: cy + 27, 'text-anchor': 'middle' },
        'P(Disease | Evidence)'
      )
    );
    svg.append(diseaseGroup);

    for (const feature of features) {
      const pos = positions.get(feature.k);
      const group = svgElement('g', {
        class: 'net-node',
        transform: `translate(${pos.x} ${pos.y})`,
        'data-feature': feature.k,
        'data-state': 'unknown',
        tabindex: '0',
        role: 'button',
        'aria-label': feature.n + '，未知，点击切换',
      });
      group.append(svgElement('rect', { x: -49, y: -17, width: 98, height: 34, rx: 10 }));
      if (feature.type === 'risk') {
        group.append(svgElement('circle', { cx: -40, cy: -7, r: 2.4, fill: '#f59e0b' }));
      }
      group.append(
        svgElement('text', { class: 'net-name', x: 0, y: -2, 'text-anchor': 'middle' }, feature.n)
      );
      group.append(
        svgElement('text', { class: 'net-state', x: 0, y: 10, 'text-anchor': 'middle' }, '未知')
      );
      state.networkNodes.set(feature.k, {
        group,
        stateText: group.querySelector('.net-state'),
        name: feature.n,
      });
      svg.append(group);
    }
  }

  function updateNetwork() {
    for (const [key, item] of state.networkNodes) {
      const value = state.evidence[key];
      const status = value === undefined ? 'unknown' : value ? 'yes' : 'no';
      item.group.dataset.state = status;
      item.stateText.textContent = status === 'unknown' ? '未知' : status === 'yes' ? '是' : '否';
      item.group.setAttribute(
        'aria-label',
        `${item.name}，${status === 'unknown' ? '未知' : status === 'yes' ? '是' : '否'}，点击切换`
      );
      const edge = state.networkEdges.get(key);
      if (edge) edge.setAttribute('class', 'net-edge ' + status);
    }
  }

  /* ------------------------------------------------------------------ *
   * 训练与评估
   * ------------------------------------------------------------------ */
  function trainModels() {
    const { data, params } = state;
    state.bn = DXBayes.estimateNetwork(
      data.train,
      data.binaryFeatures,
      data.labels,
      params.alpha
    );
    DXBayes.validate(state.bn);

    state.tree = DXTree.buildTree(data.train, data.allFeatures.map((f) => f.k), {
      maxDepth: params.maxDepth,
      minLeaf: params.minLeaf,
      labels: data.labels,
    });
    state.treeSize = DXTree.size(state.tree);

    const priorNode = state.bn.nodes.find((node) => node.id === 'Disease');
    state.prior = Object.fromEntries(priorNode.cpt.map((entry) => [entry.value, entry.p]));
  }

  function trainUnpruned() {
    if (state.unpruned) return;
    state.unpruned = DXTree.buildTree(state.data.train, state.data.allFeatures.map((f) => f.k), {
      maxDepth: null,
      minLeaf: 1,
      labels: state.data.labels,
    });
  }

  function computeEvaluation() {
    trainUnpruned();
    const { data } = state;

    const bnClassifier = (x) =>
      DXBayes.infer(state.bn, 'Disease', binaryEvidenceFrom(x)).posterior[0].value;
    const treeClassifier = (x) => DXTree.predict(state.tree, x).label;
    const unprunedClassifier = (x) => DXTree.predict(state.unpruned, x).label;

    const bn = DXTree.evaluate(data.test, data.labels, bnClassifier);
    const tree = DXTree.evaluate(data.test, data.labels, treeClassifier);
    const unpruned = DXTree.evaluate(data.test, data.labels, unprunedClassifier);

    // 深度实验固定当前最小叶样本数，观察深度如何影响留出集表现。
    const sweep = [];
    for (let depth = 1; depth <= 8; depth += 1) {
      const model = DXTree.buildTree(data.train, data.allFeatures.map((f) => f.k), {
        maxDepth: depth,
        minLeaf: state.params.minLeaf,
        labels: data.labels,
      });
      const metrics = DXTree.evaluate(data.test, data.labels, (x) => DXTree.predict(model, x).label);
      sweep.push({
        depth,
        accuracy: metrics.accuracy,
        macroF1: metrics.macroF1,
        size: DXTree.size(model),
      });
    }

    state.eval = {
      bn,
      tree,
      unpruned,
      sweep,
      bnSize: DXBayes ? state.bn.nodes.length : 0,
      treeSize: DXTree.size(state.tree),
      unprunedSize: DXTree.size(state.unpruned),
    };
  }

  /* ------------------------------------------------------------------ *
   * 推理与渲染
   * ------------------------------------------------------------------ */
  function run() {
    const start = performance.now();
    const binary = binaryEvidenceFrom(state.evidence);
    const bn = DXBayes.infer(state.bn, 'Disease', binary);

    const treeInput = { ...binary };
    if ('age' in state.evidence) treeInput.age = state.evidence.age;
    if ('sex' in state.evidence) treeInput.sex = state.evidence.sex;
    const dt = DXTree.predict(state.tree, treeInput);

    const elapsed = performance.now() - start;
    state.result = { bn, dt, elapsed, binaryEvidence: binary };
    renderResult();
  }

  function renderResult() {
    renderEvidenceUI();
    renderVerdicts();
    renderPosterior();
    renderStats();
    updateNetwork();
    renderExplain();
    renderPerf();
  }

  function renderEvidenceUI() {
    for (const chip of $$('.feat-chip')) {
      const key = chip.dataset.feature;
      const value = state.evidence[key];
      const status = value === undefined ? 'unknown' : value ? 'yes' : 'no';
      chip.dataset.state = status;
      const stateNode = chip.querySelector('.state');
      stateNode.textContent = status === 'unknown' ? '未知' : status === 'yes' ? '是' : '否';
      chip.setAttribute(
        'aria-label',
        `${chip.querySelector('.name').textContent}，${stateNode.textContent}，点击切换`
      );
    }

    $('#ageSeg').querySelectorAll('button').forEach((button) => {
      button.classList.toggle('active', (state.evidence.age || '') === button.dataset.age);
    });
    $('#sexSeg').querySelectorAll('button').forEach((button) => {
      button.classList.toggle('active', (state.evidence.sex || '') === button.dataset.sex);
    });

    const observed = observedCount();
    $('#observedCount').textContent = `已观测 ${observed} / 16`;

    const meta = $('#caseMeta');
    if (state.currentCase) {
      meta.textContent = `${state.currentCase.id} · ${state.currentCase.age} 岁 · ${state.currentCase.sex} · ${observed} / 16 项证据`;
      $('#caseSelect').value = String(state.currentCase.index);
    } else {
      meta.textContent = `手工病例 · ${observed} / 16 项证据`;
      $('#caseSelect').value = '';
    }

    const goldWrap = $('#goldWrap');
    const toggleGold = $('#toggleGold');
    if (state.currentCase) {
      toggleGold.hidden = false;
      toggleGold.textContent = state.showGold ? '隐藏测试标签' : '显示测试标签';
      if (state.showGold) {
        goldWrap.hidden = false;
        $('#goldLabel').textContent = labelName(state.currentCase.y);
      } else {
        goldWrap.hidden = true;
      }
    } else {
      goldWrap.hidden = true;
      toggleGold.hidden = true;
    }
  }

  function renderVerdicts() {
    const { bn, dt } = state.result;
    const top = bn.posterior[0];
    const second = bn.posterior[1];
    const observed = observedCount();

    $('#bnTop').textContent = labelName(top.value);
    $('#bnProb').textContent = pct(top.p);
    $('#bnMeter').style.width = Math.min(100, top.p * 100) + '%';
    $('#bnSub').textContent = !observed
      ? '无观测，输出训练集先验（五类各约 20%）'
      : top.p >= 0.99
        ? `次优：${labelName(second.value)} ${pct(second.p)} · 后验接近确定`
        : `次优：${labelName(second.value)} ${pct(second.p)} · 领先 ${pointPct(top.p - second.p)}`;

    $('#dtTop').textContent = labelName(dt.label);
    $('#dtProb').textContent = confidenceLabel(dt.confidence);
    $('#dtMeter').style.width = Math.min(100, dt.confidence * 100) + '%';
    const lastStep = dt.path[dt.path.length - 1];
    $('#dtSub').textContent = dt.fallback
      ? `在「${featureName(lastStep.feature)}」处回退 · 叶样本 ${dt.n} 条 · 叶内占比 ${confidenceLabel(dt.confidence)}`
      : `路径 ${dt.path.length} 步 · 叶样本 ${dt.n} 条 · 叶内占比 ${confidenceLabel(dt.confidence)}`;
    $('#dtMeta').textContent = `ID3 · 深度 ${state.params.maxDepth} · 最小叶 ${state.params.minLeaf}`;

    const tag = $('#agreementTag');
    if (!observed) {
      tag.className = 'agreement';
      tag.textContent = '无观测 · 先验输出';
      tag.title = '没有证据时，贝叶斯网络返回先验；决策树返回根节点多数类。';
    } else if (dt.fallback) {
      tag.className = 'agreement warn';
      tag.textContent = top.value === dt.label ? '树回退 · 标签一致' : '树回退 · 标签分歧';
      tag.title = `决策树在「${featureName(lastStep.feature)}」处缺少分支，回退到当前节点多数类（叶内占比 ${confidenceLabel(dt.confidence)}）。贝叶斯网络给出「${labelName(top.value)}」。`;
    } else if (top.value === dt.label) {
      tag.className = 'agreement ok';
      tag.textContent = '两模型一致';
      tag.title = `贝叶斯网络与决策树都给出「${labelName(top.value)}」。`;
    } else {
      tag.className = 'agreement warn';
      tag.textContent = '两模型分歧';
      tag.title = `贝叶斯网络：${labelName(top.value)}；决策树：${labelName(dt.label)}。注意二者的概率含义不同。`;
    }
  }

  function renderPosterior() {
    const { bn } = state.result;
    const container = $('#posteriorBars');
    bn.posterior.forEach((item, index) => {
      const row = state.posteriorRows.get(item.value);
      if (!row) return;
      row.row.classList.toggle('top', index === 0);
      row.fill.style.width = Math.min(100, item.p * 100) + '%';
      row.prior.style.left = ((state.prior[item.value] || 0.2) * 100).toFixed(2) + '%';
      row.pct.textContent = pct(item.p);
      row.row.title = `${labelName(item.value)}：后验 ${pct(item.p, 2)} · 先验 ${pct(state.prior[item.value] || 0.2, 2)}`;
      container.append(row.row);
    });
  }

  function renderStats() {
    const { bn, elapsed } = state.result;
    $('#statZ').textContent = formatZ(bn.z);
    $('#statObs').textContent = observedCount() + ' / 16';
    $('#statTime').textContent = formatMs(elapsed);
    $('#statPeak').textContent = bn.peak + ' 行';
  }

  /* ------------------------------------------------------------------ *
   * 解释：变量消元
   * ------------------------------------------------------------------ */
  function renderVE() {
    const { bn } = state.result;
    const summary = $('#veSummary');
    const trace = $('#veTrace');
    summary.textContent = '';
    trace.textContent = '';

    const chips = [
      ['查询', 'P(疾病 | 证据)'],
      ['证据', String(observedCount())],
      ['隐藏变量', String(bn.order.length)],
      ['证据联合概率 Z', formatZ(bn.z)],
      ['峰值因子', bn.peak + ' 行'],
    ];
    summary.append(element('b', null, '变量消元的执行摘要'));
    for (const [label, value] of chips) {
      const chip = element('span', 'summary-chip');
      chip.append(document.createTextNode(label + ' '));
      chip.append(element('em', null, value));
      summary.append(chip);
    }

    if (bn.order.length) {
      const orderBox = element('div', 'order-list');
      orderBox.append(element('span', 'order-arrow', '消元顺序'));
      bn.order.forEach((variable, index) => {
        if (index) orderBox.append(element('span', 'order-arrow', '→'));
        orderBox.append(element('span', 'summary-chip', featureName(variable)));
      });
      summary.append(orderBox);
    }

    if (!bn.trace.length) {
      const empty = element('div', 'trace-item');
      const body = element('div', 'trace-body');
      body.append(
        element(
          'p',
          null,
          '所有证据都已观测，没有隐藏变量需要消元。把 16 张受限 CPT 和疾病先验直接相乘，再归一化就得到后验。'
        )
      );
      empty.append(body);
      trace.append(empty);
      return;
    }

    bn.trace.forEach((step, index) => {
      const item = element('details', 'trace-item');
      item.open = index < 2;
      const summaryLine = element('summary');
      summaryLine.append(element('span', 'trace-idx', String(index + 1).padStart(2, '0')));
      summaryLine.append(element('span', 'trace-var', '消去 ' + featureName(step.variable)));
      summaryLine.append(
        element(
          'span',
          'trace-meta',
          `${scopeLabel(step.productScope)} · ${step.productRows} 行 → ${step.resultRows} 行`
        )
      );
      item.append(summaryLine);

      const body = element('div', 'trace-body');
      body.append(
        element(
          'p',
          null,
          `输入因子：${step.inputScopes.map((scope) => `[${scopeLabel(scope)}]`).join(' × ')}。` +
            `把共享变量取值一致的行相乘，得到 ${step.productRows} 行；对「${featureName(step.variable)}」求和后剩 ${step.resultRows} 行。`
        )
      );

      // 展示求和前的乘积因子：能直接看到每个疾病下“证据取值”的似然权重。
      const scope = step.productScope;
      const rows = step.productPreview;
      const table = element('table', 'factor-table');
      // 表格比作用域多一列“乘积权重”，列宽规则按真实列数选择。
      table.dataset.cols = String(scope.length + 1);
      const thead = element('thead');
      const headRow = element('tr');
      for (const variable of scope) {
        headRow.append(element('th', null, variable === 'Disease' ? 'Disease' : featureName(variable)));
      }
      headRow.append(element('th', null, '乘积权重'));
      thead.append(headRow);
      table.append(thead);
      const tbody = element('tbody');
      for (const row of rows) {
        const tr = element('tr');
        for (const variable of scope) {
          const value = row.a[variable];
          tr.append(
            element(
              'td',
              null,
              variable === 'Disease' ? labelName(value) : valueLabel(value)
            )
          );
        }
        tr.append(element('td', null, row.p.toFixed(6)));
        tbody.append(tr);
      }
      table.append(tbody);
      body.append(table);
      body.append(
        element(
          'p',
          null,
          `上表为求和前的乘积因子（${step.productRows} 行，展示前 ${rows.length} 行）。` +
            `对「${featureName(step.variable)}」求和后作用域变为 ${scopeLabel(step.resultScope)}，剩 ${step.resultRows} 行。`
        )
      );
      item.append(body);
      trace.append(item);
    });
  }

  /* ------------------------------------------------------------------ *
   * 解释：决策树
   * ------------------------------------------------------------------ */
  function activeTreeNodes(prediction) {
    const active = new Set();
    for (const step of prediction.path) active.add(step.node);
    active.add(prediction.node);
    return active;
  }

  function layoutTree(root) {
    const positions = new Map();
    let leaves = 0;
    let maxDepth = 0;
    const leafGap = 176;

    function walk(node, depth) {
      maxDepth = Math.max(maxDepth, depth);
      let x;
      if (!node.children) {
        x = leaves * leafGap + 88;
        leaves += 1;
      } else {
        const childXs = Object.values(node.children).map((child) => walk(child, depth + 1));
        x = (Math.min(...childXs) + Math.max(...childXs)) / 2;
      }
      positions.set(node, { x, y: 54 + depth * 108, depth });
      return x;
    }

    walk(root, 0);
    return {
      positions,
      leaves,
      maxDepth,
      width: Math.max(940, leaves * leafGap + 36),
      height: 92 + (maxDepth + 1) * 108,
    };
  }

  function renderTreeSvg(tree, prediction) {
    const active = activeTreeNodes(prediction);
    const layout = layoutTree(tree);

    // 树太大时完整布局会宽到无法阅读，只画当前判定路径。
    if (layout.leaves > 36) return renderPathOnlySvg(prediction);

    const svg = svgElement('svg', {
      viewBox: `0 0 ${layout.width} ${layout.height}`,
      role: 'img',
      'aria-label': '决策树全图，当前判定路径已高亮',
    });

    for (const [node, position] of layout.positions) {
      if (!node.children) continue;
      for (const [value, child] of Object.entries(node.children)) {
        const childPosition = layout.positions.get(child);
        const isActive = active.has(node) && active.has(child);
        const path = svgElement('path', {
          class: 'tree-edge' + (isActive ? ' active' : ''),
          d: `M ${position.x} ${position.y + 24} C ${position.x} ${position.y + 62}, ${childPosition.x} ${childPosition.y - 38}, ${childPosition.x} ${childPosition.y - 24}`,
        });
        svg.append(path);
        svg.append(
          svgElement(
            'text',
            {
              class: 'tree-edge-label' + (isActive ? ' active' : ''),
              x: (position.x + childPosition.x) / 2,
              y: (position.y + childPosition.y) / 2,
              'text-anchor': 'middle',
            },
            valueLabel(value)
          )
        );
      }
    }

    for (const [node, position] of layout.positions) {
      const isLeaf = !node.children;
      const isActive = active.has(node);
      const group = svgElement('g', { class: 'tree-node' });
      group.append(
        svgElement('rect', {
          class: `tree-box${isLeaf ? ' leaf' : ''}${isActive ? ' active' : ''}`,
          x: position.x - 78,
          y: position.y - 24,
          width: 156,
          height: 48,
          rx: 10,
        })
      );
      const title = isLeaf ? labelName(node.label) : featureName(node.feature);
      const subtitle = isLeaf
        ? `n=${node.n} · ${confidenceLabel((node.counts[node.label] || 0) / node.n)}`
        : `ΔH ${node.gain.toFixed(3)} · n=${node.n}`;
      group.append(
        svgElement(
          'text',
          {
            class: 'tree-node-title' + (isActive ? ' active' : ''),
            x: position.x,
            y: position.y - 2,
            'text-anchor': 'middle',
          },
          title
        )
      );
      group.append(
        svgElement(
          'text',
          {
            class: 'tree-node-sub' + (isActive ? ' active' : ''),
            x: position.x,
            y: position.y + 13,
            'text-anchor': 'middle',
          },
          subtitle
        )
      );
      svg.append(group);
    }
    return svg;
  }

  function renderPathOnlySvg(prediction) {
    const nodes = prediction.path.map((step) => step.node);
    if (!nodes.length || nodes[nodes.length - 1] !== prediction.node) nodes.push(prediction.node);
    const stepHeight = 86;
    const width = 700;
    const height = 40 + nodes.length * stepHeight;
    const svg = svgElement('svg', {
      viewBox: `0 0 ${width} ${height}`,
      role: 'img',
      'aria-label': '当前决策树判定路径',
    });

    nodes.forEach((node, index) => {
      const y = 34 + index * stepHeight;
      const isLeaf = !node.children;
      const box = svgElement('rect', {
        class: `tree-box${isLeaf ? ' leaf' : ''} active`,
        x: 120,
        y: y - 24,
        width: 460,
        height: 48,
        rx: 10,
      });
      svg.append(box);
      const title = isLeaf ? labelName(node.label) : featureName(node.feature);
      const subtitle = isLeaf
        ? `n=${node.n} · ${confidenceLabel((node.counts[node.label] || 0) / node.n)}`
        : `ΔH ${node.gain.toFixed(3)} · n=${node.n}`;
      svg.append(
        svgElement(
          'text',
          { class: 'tree-node-title active', x: 350, y: y - 2, 'text-anchor': 'middle' },
          title
        )
      );
      svg.append(
        svgElement(
          'text',
          { class: 'tree-node-sub active', x: 350, y: y + 13, 'text-anchor': 'middle' },
          subtitle
        )
      );

      if (index < nodes.length - 1) {
        const step = prediction.path[index];
        svg.append(
          svgElement('path', {
            class: 'tree-edge active',
            d: `M 350 ${y + 24} L 350 ${y + stepHeight - 24}`,
          })
        );
        svg.append(
          svgElement(
            'text',
            { class: 'tree-edge-label active', x: 360, y: y + stepHeight / 2 + 3 },
            `${featureName(step.feature)} = ${valueLabel(step.value)}`
          )
        );
      }
    });
    return svg;
  }

  function renderTreePanel() {
    const { dt } = state.result;
    const summary = $('#treeSummary');
    const canvas = $('#treeCanvas');
    summary.textContent = '';
    canvas.textContent = '';

    const pathRow = element('div', 'path-row');
    pathRow.append(element('span', 'path-chip', '根节点'));
    for (const step of dt.path) {
      pathRow.append(element('span', 'path-arrow', '→'));
      const chip = element('span', 'path-chip');
      chip.append(document.createTextNode(featureName(step.feature) + ' = '));
      chip.append(element('b', null, valueLabel(step.value)));
      if (step.fallback) chip.append(document.createTextNode('（回退）'));
      pathRow.append(chip);
    }
    pathRow.append(element('span', 'path-arrow', '→'));
    pathRow.append(element('span', 'path-chip leaf', labelName(dt.label)));
    summary.append(pathRow);

    const note = element('p', 'path-note');
    if (dt.fallback) {
      note.append(
        document.createTextNode(
          `在「${featureName(dt.path[dt.path.length - 1].feature)}」处没有可用分支（未知或训练中未见），回退到当前节点的多数类。`
        )
      );
    } else {
      note.append(
        document.createTextNode(
          `沿 ${dt.path.length} 个条件到达叶节点，叶内共有 ${dt.n} 条训练样本，多数类占比 ${confidenceLabel(dt.confidence)}。`
        )
      );
    }
    // 类别票数完全相同时，多数类依赖实现约定的平局规则，值得明确告诉读者。
    const maxCount = Math.max(...Object.values(dt.counts));
    const tied = Object.values(dt.counts).filter((count) => count === maxCount).length;
    if (tied > 1) {
      note.append(
        document.createTextNode(
          ` 当前节点有 ${tied} 类并列最多（各 ${maxCount} 条），按固定标签顺序取「${labelName(dt.label)}」。`
        )
      );
    }
    note.append(document.createTextNode(' 决策树的“置信度”是叶内训练频率，不是贝叶斯后验。'));
    summary.append(note);

    const stats = element('div', 'tree-stats');
    const size = state.treeSize;
    for (const text of [
      `节点 ${size.nodes}`,
      `叶 ${size.leaves}`,
      `深度 ${size.depth}`,
      `当前路径 ${dt.path.length} 步`,
    ]) {
      stats.append(element('span', null, text));
    }
    summary.append(stats);

    if (layoutTree(state.tree).leaves > 36) {
      summary.append(
        element(
          'p',
          'tiny',
          '当前树较大，完整树状图会过宽；下面只展示本次判定路径。降低深度或提高最小叶样本数可看到完整树。'
        )
      );
    }
    canvas.append(renderTreeSvg(state.tree, dt));
  }

  /* ------------------------------------------------------------------ *
   * 解释：规则库
   * ------------------------------------------------------------------ */
  function renderRules() {
    const { dt } = state.result;
    const list = $('#ruleList');
    list.textContent = '';
    const rules = DXTree.rules(state.tree);

    const summary = element('div', 'explain-summary');
    summary.append(element('b', null, `共 ${rules.length} 条叶规则`));
    summary.append(
      element('span', 'summary-chip', `当前命中：${labelName(dt.label)}`)
    );
    list.append(summary);

    for (const rule of rules) {
      const item = element('div', 'rule-item' + (rule.leaf === dt.node ? ' current' : ''));
      const ifLine = element('div', 'rule-if');
      ifLine.append(element('span', 'kw', 'IF'));
      if (!rule.conditions.length) {
        ifLine.append(element('span', 'cond', 'TRUE'));
      } else {
        rule.conditions.forEach((condition, index) => {
          if (index) ifLine.append(document.createTextNode(' AND '));
          const chip = element('span', 'cond');
          chip.textContent = `${featureName(condition.feature)} = ${valueLabel(condition.value)}`;
          ifLine.append(chip);
        });
      }
      ifLine.append(document.createTextNode('  '));
      ifLine.append(element('span', 'kw', 'THEN'));
      ifLine.append(element('span', 'rule-then', labelName(rule.label)));
      item.append(ifLine);

      const meta = element('div', 'rule-meta');
      meta.append(element('b', null, confidenceLabel(rule.confidence)));
      meta.append(document.createTextNode(`覆盖 ${rule.n} 条`));
      item.append(meta);
      list.append(item);
    }
  }

  function renderExplain() {
    if (state.explain === 've') renderVE();
    else if (state.explain === 'tree') renderTreePanel();
    else renderRules();
  }

  /* ------------------------------------------------------------------ *
   * 留出集视图
   * ------------------------------------------------------------------ */
  function renderPerf() {
    if (!state.eval) return;
    $('#perfBn').textContent = pct(state.eval.bn.accuracy);
    $('#perfDt').textContent = pct(state.eval.tree.accuracy);
    $('#perfSize').textContent = `${state.eval.treeSize.nodes} 节点 / ${state.eval.treeSize.leaves} 叶`;
  }

  function metricCard({ label, accuracy, macroF1, sub, accent, badge }) {
    const card = element('article', 'metric-card');
    card.style.setProperty('--accent', accent);
    const head = element('div', 'metric-label');
    head.append(element('i'));
    head.append(document.createTextNode(label));
    card.append(head);

    const value = element('div', 'metric-value');
    value.append(document.createTextNode((accuracy * 100).toFixed(1)));
    value.append(element('small', null, '%'));
    card.append(value);

    const detail = element('div', 'metric-sub');
    detail.append(document.createTextNode(`宏平均 F1 ${(macroF1 * 100).toFixed(1)}% · ${sub}`));
    if (badge) detail.append(element('b', null, ' ' + badge));
    card.append(detail);
    return card;
  }

  function renderMetrics() {
    const { eval: metrics } = state;
    const container = $('#evalMetrics');
    container.textContent = '';
    container.append(
      metricCard({
        label: '贝叶斯网络',
        accuracy: metrics.bn.accuracy,
        macroF1: metrics.bn.macroF1,
        sub: '17 节点 · 16 个二元证据',
        accent: '#0f766e',
      }),
      metricCard({
        label: '预剪枝决策树',
        accuracy: metrics.tree.accuracy,
        macroF1: metrics.tree.macroF1,
        sub: `深度 ${state.params.maxDepth} · 最小叶 ${state.params.minLeaf} · ${metrics.treeSize.nodes} 节点`,
        accent: '#6d28d9',
      }),
      metricCard({
        label: '未剪枝决策树',
        accuracy: metrics.unpruned.accuracy,
        macroF1: metrics.unpruned.macroF1,
        sub: `${metrics.unprunedSize.nodes} 节点 / ${metrics.unprunedSize.leaves} 叶 · 深度 ${metrics.unprunedSize.depth}`,
        accent: '#b45309',
        badge: '对照',
      })
    );
  }

  function renderCompareBars() {
    const { eval: metrics } = state;
    const container = $('#evalBars');
    container.textContent = '';
    const rows = [
      ['贝叶斯网络 · 准确率', metrics.bn.accuracy, '#0f766e'],
      ['贝叶斯网络 · 宏 F1', metrics.bn.macroF1, '#0f766e'],
      ['预剪枝树 · 准确率', metrics.tree.accuracy, '#6d28d9'],
      ['预剪枝树 · 宏 F1', metrics.tree.macroF1, '#6d28d9'],
      ['未剪枝树 · 准确率', metrics.unpruned.accuracy, '#b45309'],
      ['未剪枝树 · 宏 F1', metrics.unpruned.macroF1, '#b45309'],
    ];
    for (const [label, value, accent] of rows) {
      const row = element('div', 'compare-row');
      const head = element('div', 'compare-head');
      head.append(element('span', null, label));
      head.append(element('b', null, pct(value)));
      const track = element('div', 'compare-track');
      const fill = element('div', 'compare-fill');
      fill.style.setProperty('--accent', accent);
      fill.style.width = '0%';
      track.append(fill);
      const scale = element('div', 'compare-scale');
      scale.append(element('span', null, '0%'), element('span', null, '100%'));
      row.append(head, track, scale);
      container.append(row);
      requestAnimationFrame(() => {
        fill.style.width = Math.min(100, value * 100) + '%';
      });
    }
  }

  function renderDepthChart() {
    const sweep = state.eval.sweep;
    const container = $('#depthChart');
    container.textContent = '';
    const width = 520;
    const height = 200;
    const pad = { left: 42, right: 18, top: 18, bottom: 28 };
    const values = sweep.map((item) => item.accuracy);
    const minValue = Math.max(0, Math.min(...values) - 0.04);
    const maxValue = Math.min(1, Math.max(...values) + 0.03);
    const x = (depth) =>
      pad.left + ((depth - 1) / (sweep.length - 1)) * (width - pad.left - pad.right);
    const y = (value) =>
      pad.top + ((maxValue - value) / (maxValue - minValue || 1)) * (height - pad.top - pad.bottom);

    const svg = svgElement('svg', {
      viewBox: `0 0 ${width} ${height}`,
      role: 'img',
      'aria-label': '决策树最大深度与留出集准确率的关系',
    });
    const defs = svgElement('defs');
    const gradient = svgElement('linearGradient', {
      id: 'depthArea',
      x1: '0',
      y1: '0',
      x2: '0',
      y2: '1',
    });
    gradient.append(svgElement('stop', { offset: '0%', 'stop-color': '#0f766e', 'stop-opacity': '0.22' }));
    gradient.append(svgElement('stop', { offset: '100%', 'stop-color': '#0f766e', 'stop-opacity': '0.01' }));
    defs.append(gradient);
    svg.append(defs);

    for (let i = 0; i <= 4; i += 1) {
      const value = minValue + ((maxValue - minValue) * i) / 4;
      const yy = y(value);
      svg.append(
        svgElement('line', {
          class: 'depth-grid',
          x1: pad.left,
          x2: width - pad.right,
          y1: yy,
          y2: yy,
        })
      );
      svg.append(
        svgElement(
          'text',
          { class: 'depth-label', x: pad.left - 8, y: yy + 3, 'text-anchor': 'end' },
          (value * 100).toFixed(0) + '%'
        )
      );
    }

    const linePoints = sweep.map((item) => `${x(item.depth)},${y(item.accuracy)}`);
    const areaPoints = [
      `${x(sweep[0].depth)},${height - pad.bottom}`,
      ...linePoints,
      `${x(sweep[sweep.length - 1].depth)},${height - pad.bottom}`,
    ].join(' ');
    svg.append(svgElement('polygon', { class: 'depth-area', points: areaPoints }));
    svg.append(svgElement('polyline', { class: 'depth-line', points: linePoints.join(' ') }));

    let best = sweep[0];
    for (const item of sweep) if (item.accuracy > best.accuracy) best = item;

    sweep.forEach((item) => {
      const isCurrent = item.depth === state.params.maxDepth;
      svg.append(
        svgElement('circle', {
          class: 'depth-point' + (isCurrent ? ' current' : ''),
          cx: x(item.depth),
          cy: y(item.accuracy),
          r: isCurrent ? 5 : 3.6,
        })
      );
      svg.append(
        svgElement(
          'text',
          { class: 'depth-label', x: x(item.depth), y: height - 8, 'text-anchor': 'middle' },
          'd' + item.depth
        )
      );
      if (item === best || isCurrent) {
        svg.append(
          svgElement(
            'text',
            {
              class: 'depth-value',
              x: x(item.depth),
              y: y(item.accuracy) - 9,
              'text-anchor': 'middle',
            },
            (item.accuracy * 100).toFixed(1) + '%'
          )
        );
      }
    });

    container.append(svg);
  }

  function renderDepthTable() {
    const tbody = $('#depthTable tbody');
    tbody.textContent = '';
    let best = state.eval.sweep[0];
    for (const item of state.eval.sweep) if (item.accuracy > best.accuracy) best = item;
    for (const item of state.eval.sweep) {
      const tr = element('tr');
      if (item === best) tr.className = 'best';
      tr.append(
        element('td', null, String(item.depth)),
        element('td', null, pct(item.accuracy)),
        element('td', null, String(item.size.nodes)),
        element('td', null, String(item.size.leaves))
      );
      tbody.append(tr);
    }
  }

  function renderConfusion() {
    const container = $('#confusionMatrices');
    container.textContent = '';
    const entries = [
      ['贝叶斯网络', state.eval.bn, '#0f766e'],
      ['预剪枝决策树', state.eval.tree, '#6d28d9'],
    ];
    for (const [title, metrics, accent] of entries) {
      const card = element('div', 'cm-card');
      card.style.setProperty('--accent', accent);
      const head = element('div', 'cm-title');
      head.append(element('i'), document.createTextNode(title));
      head.append(element('span', null, '准确率 ' + pct(metrics.accuracy)));
      card.append(head);

      const table = element('table', 'cm-table');
      const thead = element('thead');
      const headRow = element('tr');
      headRow.append(element('th'));
      for (const label of metrics.labels) {
        headRow.append(element('th', null, labelName(label)));
      }
      thead.append(headRow);
      table.append(thead);

      const max = Math.max(1, ...metrics.matrix.flat());
      const tbody = element('tbody');
      metrics.matrix.forEach((row, rowIndex) => {
        const tr = element('tr');
        tr.append(element('th', 'row-head', labelName(metrics.labels[rowIndex])));
        row.forEach((count, columnIndex) => {
          const cell = element('td', 'cm-cell');
          cell.style.setProperty('--w', ((count / max) * 100).toFixed(1));
          if (count === 0) cell.classList.add('zero');
          if (rowIndex === columnIndex) cell.classList.add('diag');
          cell.textContent = String(count);
          cell.title = `真实 ${labelName(metrics.labels[rowIndex])} → 预测 ${labelName(metrics.labels[columnIndex])}：${count} 条`;
          tr.append(cell);
        });
        tbody.append(tr);
      });
      table.append(tbody);
      card.append(table);
      container.append(card);
    }
  }

  function renderClassDist() {
    const container = $('#classDist');
    container.textContent = '';
    const counts = {};
    for (const row of state.data.train) counts[row.y] = (counts[row.y] || 0) + 1;
    const max = Math.max(...Object.values(counts));
    for (const disease of state.data.diseases) {
      const count = counts[disease.k] || 0;
      const row = element('div', 'class-row');
      row.style.setProperty('--bar-color', DISEASE_COLORS[disease.k] || '#0f766e');
      row.append(element('span', null, disease.n));
      const track = element('div', 'class-track');
      const fill = element('div', 'class-fill');
      fill.style.width = (count / max) * 100 + '%';
      track.append(fill);
      row.append(track, element('b', null, String(count)));
      container.append(row);
    }
  }

  function renderEvaluation() {
    if (!state.eval) return;
    renderMetrics();
    renderCompareBars();
    renderDepthChart();
    renderDepthTable();
    renderConfusion();
    renderClassDist();
  }

  /* ------------------------------------------------------------------ *
   * 交互
   * ------------------------------------------------------------------ */
  function loadCase(index) {
    const row = state.data.test[index];
    if (!row) return;
    state.currentCase = row;
    state.showGold = true;
    state.evidence = { ...row.x };
    $('#caseSelect').value = String(index);
    run();
  }

  function clearCase() {
    state.currentCase = null;
    state.showGold = false;
    state.evidence = {};
    $('#caseSelect').value = '';
    run();
  }

  function markManual() {
    if (state.currentCase) {
      state.currentCase = null;
      state.showGold = false;
      $('#caseSelect').value = '';
    }
  }

  function cycleFeature(key) {
    const current = state.evidence[key];
    if (current === undefined) state.evidence[key] = 1;
    else if (current === 1) state.evidence[key] = 0;
    else delete state.evidence[key];
    markManual();
    run();
  }

  function setDemographic(field, value) {
    if (!value) delete state.evidence[field];
    else state.evidence[field] = value;
    markManual();
    run();
  }

  function setView(view) {
    if (!['diagnosis', 'evaluation', 'about'].includes(view)) return;
    state.view = view;
    $$('.view').forEach((section) => section.classList.toggle('active', section.id === 'view-' + view));
    $$('.nav-btn').forEach((button) => button.classList.toggle('active', button.dataset.view === view));
    window.scrollTo({ top: 0, behavior: 'auto' });
    if (view === 'evaluation') renderEvaluation();
  }

  function setExplain(tab) {
    if (!['ve', 'tree', 'rules'].includes(tab)) return;
    state.explain = tab;
    $$('.tab').forEach((button) => {
      const active = button.dataset.explain === tab;
      button.classList.toggle('active', active);
      button.setAttribute('aria-selected', String(active));
    });
    $$('.explain-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.id === 'explain-' + tab);
    });
    renderExplain();
  }

  function scheduleRetrain() {
    clearTimeout(retrainTimer);
    retrainTimer = setTimeout(retrain, 260);
  }

  function retrain() {
    state.params.alpha = Number($('#alphaRange').value);
    state.params.maxDepth = Number($('#depthRange').value);
    state.params.minLeaf = Number($('#leafRange').value);
    trainModels();
    computeEvaluation();
    renderEvaluation();
    renderPerf();
    run();
  }

  function exportResult() {
    const { bn, dt } = state.result;
    const size = state.treeSize;
    const payload = {
      generatedAt: new Date().toISOString(),
      case: state.currentCase ? state.currentCase.id : 'manual',
      gold: state.currentCase ? state.currentCase.y : null,
      evidence: state.evidence,
      params: state.params,
      bayes: {
        prior: state.prior,
        posterior: bn.posterior.map((item) => ({
          disease: item.value,
          name: labelName(item.value),
          probability: item.p,
        })),
        z: bn.z,
        eliminationOrder: bn.order,
        peakFactorRows: bn.peak,
        trace: bn.trace,
      },
      tree: {
        prediction: dt.label,
        predictionName: labelName(dt.label),
        leafConfidence: dt.confidence,
        leafSamples: dt.n,
        path: dt.path.map((step) => ({
          feature: step.feature,
          featureName: featureName(step.feature),
          value: step.value,
          fallback: step.fallback,
        })),
        size,
        maxDepth: state.params.maxDepth,
        minLeaf: state.params.minLeaf,
      },
      disclaimer: '仅用于教学，不构成任何形式的医疗建议或临床决策依据。',
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `dx-result-${payload.case}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function bindEvents() {
    // 视图切换
    document.addEventListener('click', (event) => {
      const target = event.target.closest('[data-view]');
      if (!target) return;
      if (target.tagName === 'A' && target.getAttribute('href')?.startsWith('http')) return;
      event.preventDefault();
      setView(target.dataset.view);
    });

    // 特征三态切换
    $('#featureGrid').addEventListener('click', (event) => {
      const chip = event.target.closest('.feat-chip');
      if (chip) cycleFeature(chip.dataset.feature);
    });

    // 网络图节点也支持三态切换
    $('#networkSvg').addEventListener('click', (event) => {
      const node = event.target.closest('[data-feature]');
      if (node) cycleFeature(node.dataset.feature);
    });
    $('#networkSvg').addEventListener('keydown', (event) => {
      const node = event.target.closest('[data-feature]');
      if (node && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault();
        cycleFeature(node.dataset.feature);
      }
    });

    // 年龄 / 性别
    $('#ageSeg').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-age]');
      if (!button) return;
      const next = state.evidence.age === button.dataset.age ? '' : button.dataset.age;
      setDemographic('age', next);
    });
    $('#sexSeg').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-sex]');
      if (!button) return;
      const next = state.evidence.sex === button.dataset.sex ? '' : button.dataset.sex;
      setDemographic('sex', next);
    });

    // 病例选择
    $('#caseSelect').addEventListener('change', (event) => {
      if (event.target.value === '') clearCase();
      else loadCase(Number(event.target.value));
    });
    $('#randomCase').addEventListener('click', () => {
      loadCase(Math.floor(Math.random() * state.data.test.length));
    });
    $('#hideNegatives').addEventListener('click', () => {
      for (const key of state.data.binaryFeatures) {
        if (state.evidence[key] === 0) delete state.evidence[key];
      }
      markManual();
      run();
    });
    $('#blankCase').addEventListener('click', clearCase);
    $('#toggleGold').addEventListener('click', () => {
      state.showGold = !state.showGold;
      renderEvidenceUI();
    });

    // 参数
    for (const [id, output, digits] of [
      ['alphaRange', 'alphaOut', 1],
      ['depthRange', 'depthOut', 0],
      ['leafRange', 'leafOut', 0],
    ]) {
      const input = $('#' + id);
      input.addEventListener('input', () => {
        const value = Number(input.value);
        $('#' + output).textContent = digits ? value.toFixed(digits) : String(value);
        scheduleRetrain();
      });
    }
    $('#retrainBtn').addEventListener('click', () => {
      clearTimeout(retrainTimer);
      retrain();
    });

    // 解释 tab
    $$('.tab').forEach((button) => {
      button.addEventListener('click', () => setExplain(button.dataset.explain));
    });

    // 导出
    $('#exportBtn').addEventListener('click', exportResult);
  }

  /* ------------------------------------------------------------------ *
   * 启动
   * ------------------------------------------------------------------ */
  function fatal(error) {
    console.error(error);
    const box = element('div');
    box.style.cssText =
      'position:fixed;inset:16px 16px auto 16px;z-index:999;background:#fff1f2;border:1px solid #fecdd3;color:#9f1239;border-radius:12px;padding:14px 18px;font:13px/1.6 system-ui;box-shadow:0 12px 30px rgba(0,0,0,.12)';
    box.textContent = '页面初始化失败：' + (error && error.message ? error.message : String(error));
    document.body.prepend(box);
  }

  function init() {
    if (!window.DDXPLUS) throw new Error('未找到 data/ddxplus.js 中的 window.DDXPLUS 数据');
    state.data = DXData.decode(window.DDXPLUS);

    buildCaseSelect();
    buildFeatureGrid();
    buildPosteriorRows();
    buildNetwork();
    bindEvents();

    trainModels();
    computeEvaluation();

    loadCase(156);
    renderEvaluation();
    renderPerf();
    setView('diagnosis');
  }

  try {
    init();
  } catch (error) {
    fatal(error);
  }
})();
