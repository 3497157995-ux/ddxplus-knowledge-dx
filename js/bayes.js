/*
 * bayes.js — 从计数表到贝叶斯网络后验，全部从零实现。
 *
 * 网络结构（与课程教程一致）：
 *   Disease（5 个取值）→ 16 个二值证据节点。
 * 给定疾病后，16 个证据条件独立，因此模型是一个朴素贝叶斯网络。
 *
 * 推理没有调用现成概率库：
 *   1. 把每张 CPT 限制到当前证据，得到因子；
 *   2. 对隐藏变量逐个做“因子相乘 → 求和消元”；
 *   3. 最后归一化，得到 P(Disease | evidence)。
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.DXBayes = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const EPS = 1e-12;

  /* ------------------------------------------------------------------ *
   * 1. 参数估计：只用训练集。拉普拉斯平滑避免零概率。
   * ------------------------------------------------------------------ */
  function estimateNetwork(rows, features, labels, alpha = 1) {
    if (!Array.isArray(rows) || rows.length === 0) throw new Error('训练集不能为空');
    if (!(alpha > 0)) throw new Error('平滑系数 α 必须大于 0');
    if (!labels.length) throw new Error('疾病类别不能为空');

    const totals = Object.create(null);
    const positive = new Map();
    for (const row of rows) {
      totals[row.y] = (totals[row.y] || 0) + 1;
      for (const key of features) {
        if (row.x[key] === 1) {
          const mapKey = row.y + '\u0001' + key;
          positive.set(mapKey, (positive.get(mapKey) || 0) + 1);
        }
      }
    }

    const nodes = [];
    const prior = labels.map((label) => ({
      when: {},
      value: label,
      p: ((totals[label] || 0) + alpha) / (rows.length + alpha * labels.length),
    }));
    nodes.push({
      id: 'Disease',
      name: '疾病类别',
      type: 'disease',
      parents: [],
      domain: labels.slice(),
      cpt: prior,
    });

    for (const feature of features) {
      const cpt = [];
      for (const label of labels) {
        const n = totals[label] || 0;
        const yes = positive.get(label + '\u0001' + feature) || 0;
        const pYes = (yes + alpha) / (n + 2 * alpha);
        // 同一父值下 P(是) + P(否) = 1，检查时可直接验证。
        cpt.push({ when: { Disease: label }, value: 1, p: pYes });
        cpt.push({ when: { Disease: label }, value: 0, p: 1 - pYes });
      }
      nodes.push({
        id: feature,
        name: feature,
        type: 'evidence',
        parents: ['Disease'],
        domain: [0, 1],
        cpt,
      });
    }

    return {
      name: '17 节点朴素贝叶斯网络',
      query: 'Disease',
      alpha,
      trainingRows: rows.length,
      nodes,
      labels: labels.slice(),
    };
  }

  // 结构、CPT 完整性与归一化检查。测试和页面初始化都会调用。
  function validate(model) {
    const seen = new Set();
    const byId = new Map(model.nodes.map((node) => [node.id, node]));
    if (byId.size !== model.nodes.length) throw new Error('节点 ID 重复');
    for (const node of model.nodes) {
      if (!node.domain.length) throw new Error('节点取值域为空：' + node.id);
      if (new Set(node.domain).size !== node.domain.length) throw new Error('取值域重复：' + node.id);
      for (const parent of node.parents) {
        if (!seen.has(parent)) throw new Error('节点顺序必须满足拓扑序：' + node.id);
      }
      // 枚举父节点的所有取值组合，逐一检查 CPT 行是否齐全且概率和为 1。
      let assignments = [{}];
      for (const parent of node.parents) {
        const parentNode = byId.get(parent);
        assignments = assignments.flatMap((assignment) =>
          parentNode.domain.map((value) => ({ ...assignment, [parent]: value }))
        );
      }
      for (const assignment of assignments) {
        let sum = 0;
        for (const value of node.domain) {
          const matches = node.cpt.filter(
            (entry) =>
              entry.value === value &&
              node.parents.every((parent) => entry.when[parent] === assignment[parent])
          );
          if (matches.length !== 1) throw new Error('CPT 缺行或重复：' + node.id);
          const p = matches[0].p;
          if (!Number.isFinite(p) || p < 0 || p > 1) throw new Error('CPT 概率非法：' + node.id);
          sum += p;
        }
        if (Math.abs(sum - 1) > 1e-9) throw new Error('CPT 未归一化：' + node.id);
      }
      seen.add(node.id);
    }
    return true;
  }

  /* ------------------------------------------------------------------ *
   * 2. 因子运算。因子 = { vars: [变量名], rows: [{ a: {变量: 值}, p }] }。
   * ------------------------------------------------------------------ */
  function multiply(left, right) {
    const shared = left.vars.filter((variable) => right.vars.includes(variable));
    const vars = left.vars.concat(right.vars.filter((variable) => !left.vars.includes(variable)));
    const rows = [];
    for (const a of left.rows) {
      for (const b of right.rows) {
        // 只有共享变量取值一致的行才能合并，权重相乘。
        if (!shared.every((variable) => a.a[variable] === b.a[variable])) continue;
        rows.push({ a: { ...a.a, ...b.a }, p: a.p * b.p });
      }
    }
    return { vars, rows };
  }

  function sumOut(factor, variable) {
    if (!factor.vars.includes(variable)) throw new Error('因子中不存在变量：' + variable);
    const vars = factor.vars.filter((key) => key !== variable);
    const groups = new Map();
    for (const row of factor.rows) {
      const a = {};
      for (const key of vars) a[key] = row.a[key];
      const key = JSON.stringify(a);
      if (!groups.has(key)) groups.set(key, { a, p: 0 });
      groups.get(key).p += row.p;
    }
    return { vars, rows: [...groups.values()] };
  }

  function identityFactor() {
    return { vars: [], rows: [{ a: {}, p: 1 }] };
  }

  // 把某个节点的 CPT 变成“代入证据之后”的因子。
  // 证据变量从因子作用域里消失；未观测变量保留，等待求和。
  function factorForNode(node, evidence) {
    const fullVars = node.parents.concat(node.id);
    const vars = fullVars.filter((variable) => !(variable in evidence));
    const rows = [];
    for (const entry of node.cpt) {
      const assignment = { ...entry.when, [node.id]: entry.value };
      if (!fullVars.every((variable) => assignment[variable] !== undefined)) {
        throw new Error('CPT 行缺少父节点取值：' + node.id);
      }
      let matches = true;
      for (const key of Object.keys(evidence)) {
        if (key in assignment && assignment[key] !== evidence[key]) {
          matches = false;
          break;
        }
      }
      if (!matches) continue;
      const a = {};
      for (const variable of vars) a[variable] = assignment[variable];
      rows.push({ a, p: entry.p });
    }
    return { vars, rows };
  }

  function previewFactor(factor, limit = 8) {
    return factor.rows.slice(0, limit).map((row) => ({ a: { ...row.a }, p: row.p }));
  }

  /* ------------------------------------------------------------------ *
   * 3. 变量消元推理。
   * ------------------------------------------------------------------ */
  function infer(model, query, evidence = {}, order) {
    const byId = new Map(model.nodes.map((node) => [node.id, node]));
    if (!byId.has(query)) throw new Error('查询变量不存在：' + query);
    if (query in evidence) throw new Error('查询变量已被观测，不能再查询它');

    for (const [key, value] of Object.entries(evidence)) {
      const node = byId.get(key);
      if (!node) throw new Error('证据变量不存在：' + key);
      if (!node.domain.includes(value)) throw new Error(`证据取值非法：${key}=${value}`);
    }

    const hidden = model.nodes
      .map((node) => node.id)
      .filter((id) => id !== query && !(id in evidence));
    if (!order) order = hidden;
    if (
      order.length !== hidden.length ||
      new Set(order).size !== hidden.length ||
      order.some((id) => !hidden.includes(id))
    ) {
      throw new Error('消元顺序必须恰好包含全部隐藏变量');
    }

    let factors = model.nodes.map((node) => factorForNode(node, evidence));
    const initialRows = factors.map((factor) => factor.rows.length);
    let peak = Math.max(0, ...initialRows);
    const trace = [];

    for (const variable of order) {
      const bucket = factors.filter((factor) => factor.vars.includes(variable));
      if (!bucket.length) throw new Error('没有因子包含变量：' + variable);
      const product = bucket.reduce((acc, factor) => multiply(acc, factor), identityFactor());
      const result = sumOut(product, variable);
      peak = Math.max(peak, product.rows.length, result.rows.length);
      trace.push({
        variable,
        inputScopes: bucket.map((factor) => factor.vars.slice()),
        productScope: product.vars.slice(),
        productRows: product.rows.length,
        // 展示“求和之前”的乘积因子：学生能看到各疾病下的似然权重，
        // 而不是只看到求和后常常为 1 的边际因子。
        productPreview: previewFactor(product, 12),
        resultScope: result.vars.slice(),
        resultRows: result.rows.length,
        preview: previewFactor(result),
      });
      factors = factors.filter((factor) => !factor.vars.includes(variable));
      factors.push(result);
    }

    const final = factors.reduce((acc, factor) => multiply(acc, factor), identityFactor());
    const z = final.rows.reduce((sum, row) => sum + row.p, 0);
    if (!(z > EPS)) throw new Error('证据的联合概率为 0，后验无定义');

    const posterior = byId.get(query).domain.map((value) => ({
      value,
      p:
        final.rows
          .filter((row) => row.a[query] === value)
          .reduce((sum, row) => sum + row.p, 0) / z,
    }));
    posterior.sort((a, b) => b.p - a.p);

    return {
      posterior,
      z,
      order: order.slice(),
      trace,
      peak,
      initialRows,
      evidence: { ...evidence },
    };
  }

  /* ------------------------------------------------------------------ *
   * 4. 枚举法。作为独立 oracle，仅用于测试和结果对照。
   *    枚举 5 × 2^16 个完整赋值，直接按联合分布求和。
   * ------------------------------------------------------------------ */
  function buildLookup(model) {
    const lookup = new Map();
    for (const node of model.nodes) {
      const table = new Map();
      const fullVars = node.parents.concat(node.id);
      for (const entry of node.cpt) {
        const assignment = { ...entry.when, [node.id]: entry.value };
        const key = JSON.stringify(fullVars.map((variable) => assignment[variable]));
        table.set(key, entry.p);
      }
      lookup.set(node.id, { node, table, fullVars });
    }
    return lookup;
  }

  function enumeratePosterior(model, query, evidence = {}) {
    const byId = new Map(model.nodes.map((node) => [node.id, node]));
    if (!byId.has(query)) throw new Error('查询变量不存在：' + query);
    const lookup = buildLookup(model);
    const queryNode = byId.get(query);
    // 把查询变量也纳入枚举，才能从完整赋值中直接读出联合概率。
    const variables = model.nodes.map((node) => node.id);
    const base = { ...evidence };

    const totals = new Map(queryNode.domain.map((value) => [value, 0]));
    let z = 0;

    function joint(assignment) {
      let p = 1;
      for (const node of model.nodes) {
        const item = lookup.get(node.id);
        const key = JSON.stringify(item.fullVars.map((variable) => assignment[variable]));
        const value = item.table.get(key);
        if (value === undefined) throw new Error('枚举时缺少 CPT 行：' + node.id);
        p *= value;
        if (p === 0) break;
      }
      return p;
    }

    function walk(index, assignment) {
      if (index === variables.length) {
        const p = joint(assignment);
        if (p > 0) {
          totals.set(assignment[query], totals.get(assignment[query]) + p);
          z += p;
        }
        return;
      }
      const variable = variables[index];
      const node = byId.get(variable);
      const domain = variable in base ? [base[variable]] : node.domain;
      for (const value of domain) {
        assignment[variable] = value;
        walk(index + 1, assignment);
      }
      delete assignment[variable];
    }

    walk(0, {});
    if (!(z > EPS)) throw new Error('证据的联合概率为 0，后验无定义');
    const posterior = queryNode.domain
      .map((value) => ({ value, p: totals.get(value) / z }))
      .sort((a, b) => b.p - a.p);
    return { posterior, z };
  }

  return {
    estimateNetwork,
    validate,
    multiply,
    sumOut,
    factorForNode,
    infer,
    enumeratePosterior,
  };
});
