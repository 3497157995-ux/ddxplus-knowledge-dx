/*
 * tree.js — 手写 ID3 决策树：熵、信息增益、预剪枝、预测与规则提取。
 *
 * 与贝叶斯网络不同，决策树不假设“给定疾病后症状独立”，
 * 而是在每个节点挑一个能最大程度降低标签不确定性的问题。
 *
 * 预剪枝规则（与教程一致）：
 *   - 树的深度不超过 maxDepth；
 *   - 每个候选分支至少包含 minLeaf 条训练记录；
 *   - 信息增益必须为正。
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.DXTree = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  function countLabels(rows) {
    const counts = {};
    for (const row of rows) counts[row.y] = (counts[row.y] || 0) + 1;
    return counts;
  }

  function entropy(rows) {
    if (!rows.length) return 0;
    const counts = countLabels(rows);
    let h = 0;
    for (const count of Object.values(counts)) {
      const p = count / rows.length;
      h -= p * Math.log2(p);
    }
    return h;
  }

  // 按某个特征的取值分组，计算“分裂前熵 − 分裂后加权熵”。
  function splitScore(rows, feature) {
    const groups = {};
    for (const row of rows) {
      const value = String(row.x[feature]);
      (groups[value] || (groups[value] = [])).push(row);
    }
    let weighted = 0;
    for (const group of Object.values(groups)) {
      weighted += (group.length / rows.length) * entropy(group);
    }
    return {
      feature,
      groups,
      gain: entropy(rows) - weighted,
      weightedEntropy: weighted,
    };
  }

  // 票数相同时按 labels 的固定顺序打破平局，保证每次训练结果一致。
  function majority(counts, labels) {
    let best = labels[0];
    let bestCount = -1;
    for (const label of labels) {
      const count = counts[label] || 0;
      if (count > bestCount) {
        best = label;
        bestCount = count;
      }
    }
    return best;
  }

  function buildTree(rows, features, options = {}) {
    if (!Array.isArray(rows) || rows.length === 0) throw new Error('训练集不能为空');
    if (!features.length) throw new Error('候选特征不能为空');
    const maxDepth = options.maxDepth === undefined ? 4 : options.maxDepth;
    const minLeaf = options.minLeaf === undefined ? 8 : options.minLeaf;
    const minGain = options.minGain === undefined ? 1e-9 : options.minGain;
    if (maxDepth !== null && (!Number.isInteger(maxDepth) || maxDepth < 0)) {
      throw new Error('maxDepth 必须是非负整数或 null');
    }
    if (!Number.isInteger(minLeaf) || minLeaf < 1) throw new Error('minLeaf 必须是正整数');

    // 从训练数据推断类别顺序；调用方也可以显式传入，保证跨树一致。
    const labels = options.labels && options.labels.length
      ? options.labels.slice()
      : [...new Set(rows.map((row) => row.y))];

    function grow(subset, available, depth) {
      const counts = countLabels(subset);
      const label = majority(counts, labels);
      const node = {
        label,
        counts,
        n: subset.length,
        depth,
        feature: null,
        gain: 0,
        children: null,
      };

      if (
        Object.keys(counts).length <= 1 ||
        (maxDepth !== null && depth >= maxDepth) ||
        available.length === 0 ||
        subset.length < 2 * minLeaf
      ) {
        return node;
      }

      const candidates = [];
      for (const feature of available) {
        const score = splitScore(subset, feature);
        const sizes = Object.values(score.groups).map((group) => group.length);
        if (sizes.length > 1 && Math.min(...sizes) >= minLeaf && score.gain > minGain) {
          candidates.push(score);
        }
      }
      if (!candidates.length) return node;

      // 稳定排序：增益相同就保留特征原顺序。
      candidates.sort((a, b) => b.gain - a.gain);
      const best = candidates[0];
      const remaining = available.filter((feature) => feature !== best.feature);

      node.feature = best.feature;
      node.gain = best.gain;
      node.children = {};
      for (const [value, group] of Object.entries(best.groups)) {
        node.children[value] = grow(group, remaining, depth + 1);
      }
      return node;
    }

    return grow(rows, features.slice(), 0);
  }

  function predict(tree, x) {
    if (!tree) throw new Error('模型尚未训练');
    let node = tree;
    const path = [];
    while (node.children) {
      const feature = node.feature;
      const hasValue = Object.prototype.hasOwnProperty.call(x, feature);
      const raw = hasValue ? x[feature] : undefined;
      const key = raw === undefined || raw === null ? null : String(raw);
      const child =
        key !== null && Object.prototype.hasOwnProperty.call(node.children, key)
          ? node.children[key]
          : null;
      path.push({
        feature,
        value: key === null ? null : raw,
        fallback: !child,
        node,
      });
      if (!child) break;
      node = child;
    }
    return {
      label: node.label,
      path,
      node,
      n: node.n,
      counts: node.counts,
      confidence: node.n ? (node.counts[node.label] || 0) / node.n : 0,
      fallback: Boolean(path.length && path[path.length - 1].fallback),
    };
  }

  function rules(tree, conditions = []) {
    if (!tree.children) {
      return [
        {
          conditions: conditions.slice(),
          label: tree.label,
          n: tree.n,
          counts: tree.counts,
          confidence: (tree.counts[tree.label] || 0) / tree.n,
          leaf: tree,
        },
      ];
    }
    const out = [];
    for (const [value, child] of Object.entries(tree.children)) {
      out.push(...rules(child, conditions.concat([{ feature: tree.feature, value }])));
    }
    return out;
  }

  function size(tree) {
    if (!tree.children) return { nodes: 1, leaves: 1, depth: 0 };
    const children = Object.values(tree.children).map(size);
    return {
      nodes: 1 + children.reduce((sum, item) => sum + item.nodes, 0),
      leaves: children.reduce((sum, item) => sum + item.leaves, 0),
      depth: 1 + Math.max(...children.map((item) => item.depth)),
    };
  }

  function evaluate(rows, labels, classifier) {
    if (!rows.length) throw new Error('评估集不能为空');
    const index = new Map(labels.map((label, i) => [label, i]));
    const matrix = labels.map(() => labels.map(() => 0));
    let correct = 0;
    for (const row of rows) {
      const predicted = classifier(row.x);
      if (!index.has(row.y) || !index.has(predicted)) {
        throw new Error('评估结果出现未知类别');
      }
      matrix[index.get(row.y)][index.get(predicted)] += 1;
      if (predicted === row.y) correct += 1;
    }

    const perClass = labels.map((label, i) => {
      const tp = matrix[i][i];
      const fp = matrix.reduce((sum, row, r) => sum + (r === i ? 0 : row[i]), 0);
      const fn = matrix[i].reduce((sum, value, c) => sum + (c === i ? 0 : value), 0);
      const precision = tp + fp ? tp / (tp + fp) : 0;
      const recall = tp + fn ? tp / (tp + fn) : 0;
      const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
      return { label, tp, fp, fn, precision, recall, f1, support: tp + fn };
    });

    return {
      n: rows.length,
      accuracy: correct / rows.length,
      matrix,
      labels: labels.slice(),
      perClass,
      macroF1: perClass.reduce((sum, item) => sum + item.f1, 0) / labels.length,
    };
  }

  return { entropy, splitScore, buildTree, predict, rules, size, evaluate };
});
