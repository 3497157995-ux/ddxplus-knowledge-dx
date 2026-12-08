/*
 * 无第三方依赖的算法自检。
 * 运行：node tests/test.cjs
 *
 * 重点：
 *   - 变量消元与独立枚举 oracle 对齐；
 *   - ID3 的规则覆盖全部训练集；
 *   - 留出集指标与课程教程一致（允许极小数值误差）。
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');

const DXData = require('../js/data.js');
const DXBayes = require('../js/bayes.js');
const DXTree = require('../js/tree.js');

const dataFile = path.join(__dirname, '..', 'data', 'ddxplus.js');
const source = fs.readFileSync(dataFile, 'utf8');
const marker = 'window.DDXPLUS =';
const payload = source.slice(source.indexOf(marker) + marker.length).trim().replace(/;\s*$/, '');
const raw = JSON.parse(payload);
const data = DXData.decode(raw);

let passed = 0;
const failures = [];

function test(name, fn) {
  try {
    fn();
    passed += 1;
    console.log('  ✓ ' + name);
  } catch (error) {
    failures.push({ name, error });
    console.log('  ✗ ' + name);
  }
}

function close(actual, expected, tolerance, label) {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${label || 'value'}: expected ${expected}, got ${actual}`
  );
}

function evidenceFor(row, keys = data.binaryFeatures) {
  const evidence = {};
  for (const key of keys) if (key in row.x) evidence[key] = row.x[key];
  return evidence;
}

console.log('\n[1] 数据解码');
test('训练/测试规模为 4000 / 1000，16 特征、5 类疾病', () => {
  assert.strictEqual(data.train.length, 4000);
  assert.strictEqual(data.test.length, 1000);
  assert.strictEqual(data.binaryFeatures.length, 16);
  assert.strictEqual(data.labels.length, 5);
});
test('每条病例包含 16 位证据、年龄段与性别', () => {
  const row = data.train[0];
  assert.strictEqual(Object.keys(row.x).length, 18);
  assert.ok(data.ageGroups.includes(row.x.age));
  assert.ok(['女', '男'].includes(row.x.sex));
  assert.strictEqual(row.id, 'train-0');
});
test('疾病索引与标签顺序一致', () => {
  assert.deepStrictEqual(data.labels, ['urti', 'bron', 'pneu', 'flu', 'sinu']);
  assert.strictEqual(data.labelName.pneu, '肺炎');
});

console.log('\n[2] 贝叶斯网络与 CPT');
const bn = DXBayes.estimateNetwork(data.train, data.binaryFeatures, data.labels, 1);
test('17 个节点且结构校验通过', () => {
  assert.strictEqual(bn.nodes.length, 17);
  assert.strictEqual(DXBayes.validate(bn), true);
});
test('所有 CPT 在父值下归一化', () => {
  for (const node of bn.nodes) {
    if (node.id === 'Disease') {
      close(node.cpt.reduce((sum, item) => sum + item.p, 0), 1, 1e-12, 'Disease prior');
    } else {
      for (const label of data.labels) {
        const yes = node.cpt.find((item) => item.when.Disease === label && item.value === 1).p;
        const no = node.cpt.find((item) => item.when.Disease === label && item.value === 0).p;
        close(yes + no, 1, 1e-12, node.id + '/' + label);
      }
    }
  }
});
test('无证据时后验等于先验（五类均衡）', () => {
  const result = DXBayes.infer(bn, 'Disease', {});
  assert.strictEqual(result.posterior.length, 5);
  for (const item of result.posterior) close(item.p, 0.2, 1e-12, item.value);
  assert.strictEqual(result.trace.length, 16);
  close(result.z, 1, 1e-12, 'z');
});
test('拉普拉斯平滑 α=2 仍保持 CPT 归一化', () => {
  const smoothed = DXBayes.estimateNetwork(data.train, data.binaryFeatures, data.labels, 2);
  assert.strictEqual(DXBayes.validate(smoothed), true);
  const node = smoothed.nodes.find((item) => item.id === 'E_123');
  for (const label of data.labels) {
    const sum = node.cpt
      .filter((item) => item.when.Disease === label)
      .reduce((total, item) => total + item.p, 0);
    close(sum, 1, 1e-12, label);
  }
});

console.log('\n[3] 变量消元 vs 枚举法');
const oracleCases = [
  {},
  { E_201: 1 },
  { E_201: 1, E_123: 0 },
  { E_181: 1, E_97: 0, E_201: 1, E_77: 0, E_66: 1 },
];
for (const evidence of oracleCases) {
  test('后验与独立枚举一致：' + (Object.keys(evidence).join(',') || '无证据'), () => {
    const ve = DXBayes.infer(bn, 'Disease', evidence);
    const oracle = DXBayes.enumeratePosterior(bn, 'Disease', evidence);
    assert.strictEqual(ve.posterior.length, 5);
    for (let i = 0; i < ve.posterior.length; i += 1) {
      close(ve.posterior[i].p, oracle.posterior[i].p, 1e-9, ve.posterior[i].value);
    }
    close(ve.z, oracle.z, 1e-12, 'z');
    close(ve.posterior.reduce((sum, item) => sum + item.p, 0), 1, 1e-12, 'sum posterior');
  });
}
test('全部证据已观测时无需消元', () => {
  const result = DXBayes.infer(bn, 'Disease', evidenceFor(data.test[156]));
  assert.strictEqual(result.trace.length, 0);
  assert.strictEqual(result.posterior[0].value, data.test[156].y);
});
test('非法证据会被拒绝', () => {
  assert.throws(() => DXBayes.infer(bn, 'Disease', { E_201: 2 }), /证据取值非法/);
  assert.throws(() => DXBayes.infer(bn, 'Disease', { NOPE: 1 }), /证据变量不存在/);
  assert.throws(() => DXBayes.infer(bn, 'Disease', { Disease: 'urti' }), /查询变量已被观测/);
});

console.log('\n[4] 决策树');
const treeFeatures = data.allFeatures.map((feature) => feature.k);
const tree = DXTree.buildTree(data.train, treeFeatures, {
  maxDepth: 4,
  minLeaf: 8,
  labels: data.labels,
});
test('默认树为 17 节点 / 9 叶 / 深度 4', () => {
  assert.deepStrictEqual(DXTree.size(tree), { nodes: 17, leaves: 9, depth: 4 });
});
test('根节点选择 COPD 史，信息增益约 0.577', () => {
  assert.strictEqual(tree.feature, 'E_123');
  close(tree.gain, 0.5770012989308757, 1e-9, 'root gain');
});
test('规则覆盖全部 4000 条训练样本', () => {
  const allRules = DXTree.rules(tree);
  assert.strictEqual(allRules.length, 9);
  assert.strictEqual(allRules.reduce((sum, rule) => sum + rule.n, 0), 4000);
});
test('空证据在根节点回退到多数类', () => {
  const prediction = DXTree.predict(tree, {});
  assert.strictEqual(prediction.fallback, true);
  assert.strictEqual(prediction.path.length, 1);
  assert.strictEqual(prediction.label, 'urti');
});
test('完整病例 test-156 的路径与教程一致', () => {
  const prediction = DXTree.predict(tree, data.test[156].x);
  assert.strictEqual(prediction.label, 'urti');
  assert.strictEqual(prediction.fallback, false);
  assert.deepStrictEqual(
    prediction.path.map((step) => step.feature),
    ['E_123', 'E_88', 'E_97', 'E_94']
  );
  assert.strictEqual(prediction.n, 729);
  close(prediction.confidence, 0.8491083676268861, 1e-12, 'leaf confidence');
});
test('深度限制生效', () => {
  const shallow = DXTree.buildTree(data.train, treeFeatures, {
    maxDepth: 2,
    minLeaf: 8,
    labels: data.labels,
  });
  assert.ok(DXTree.size(shallow).depth <= 2);
});
test('最小叶样本数生效', () => {
  const conservative = DXTree.buildTree(data.train, treeFeatures, {
    maxDepth: 8,
    minLeaf: 32,
    labels: data.labels,
  });
  for (const rule of DXTree.rules(conservative)) assert.ok(rule.n >= 32, 'leaf ' + rule.n);
});
test('训练结果可复现', () => {
  const again = DXTree.buildTree(data.train, treeFeatures, {
    maxDepth: 4,
    minLeaf: 8,
    labels: data.labels,
  });
  assert.strictEqual(JSON.stringify(again), JSON.stringify(tree));
});

console.log('\n[5] 留出集评估');
function bnClassify(x) {
  return DXBayes.infer(bn, 'Disease', evidenceFor({ x })).posterior[0].value;
}
const bnEval = DXTree.evaluate(data.test, data.labels, bnClassify);
const treeEval = DXTree.evaluate(data.test, data.labels, (x) => DXTree.predict(tree, x).label);
const unpruned = DXTree.buildTree(data.train, treeFeatures, {
  maxDepth: null,
  minLeaf: 1,
  labels: data.labels,
});
const unprunedEval = DXTree.evaluate(data.test, data.labels, (x) => DXTree.predict(unpruned, x).label);

test('贝叶斯网络留出集准确率约 97.8%', () => close(bnEval.accuracy, 0.978, 0.0005, 'BN accuracy'));
test('预剪枝树留出集准确率约 85.8%', () => close(treeEval.accuracy, 0.858, 0.0005, 'tree accuracy'));
test('未剪枝树留出集准确率约 96.9%', () => close(unprunedEval.accuracy, 0.969, 0.0005, 'unpruned accuracy'));
test('混淆矩阵每行合计 200（测试集五类均衡）', () => {
  for (const metrics of [bnEval, treeEval, unprunedEval]) {
    for (const row of metrics.matrix) {
      assert.strictEqual(row.reduce((sum, value) => sum + value, 0), 200);
    }
  }
});
test('宏平均 F1 在合理范围内', () => {
  for (const metrics of [bnEval, treeEval, unprunedEval]) {
    assert.ok(metrics.macroF1 > 0.8 && metrics.macroF1 <= 1);
  }
});

console.log('\n[6] 输入校验');
test('空训练集与非法参数会报错', () => {
  assert.throws(() => DXBayes.estimateNetwork([], data.binaryFeatures, data.labels), /训练集不能为空/);
  assert.throws(() => DXBayes.estimateNetwork(data.train, data.binaryFeatures, data.labels, 0), /平滑系数/);
  assert.throws(() => DXTree.buildTree([], treeFeatures, { labels: data.labels }), /训练集不能为空/);
  assert.throws(
    () => DXTree.buildTree(data.train, treeFeatures, { maxDepth: -1, labels: data.labels }),
    /maxDepth/
  );
});

console.log(`\n结果：${passed} 项通过，${failures.length} 项失败`);
if (failures.length) {
  for (const failure of failures) {
    console.error('\n✗ ' + failure.name);
    console.error(failure.error.stack || failure.error.message);
  }
  process.exit(1);
}
console.log('全部算法自检通过。');
