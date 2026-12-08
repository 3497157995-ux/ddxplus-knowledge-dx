/*
 * data.js — 把课程数据文件解码成“模型可以直接吃的”记录。
 *
 * 原始一行是 [年龄, 性别编码, 疾病索引, 证据位掩码]：
 *   - 证据位掩码的第 j 位对应 features[j]，1 表示该证据为“是”；
 *   - 性别编码沿用课程约定：0 = 女，1 = 男；
 *   - 疾病索引对应 diseases 数组。
 *
 * 这里只做数据整形，不估计任何参数，避免把训练/测试信息混在一起。
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.DXData = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const AGE_GROUPS = ['未成年', '18–39', '40–64', '65+'];

  // ID3 需要离散取值，因此把连续年龄放进四个教学区间。
  function ageGroup(age) {
    if (age < 18) return '未成年';
    if (age < 40) return '18–39';
    if (age < 65) return '40–64';
    return '65+';
  }

  function decode(raw) {
    if (!raw || !Array.isArray(raw.features) || !Array.isArray(raw.diseases)) {
      throw new Error('数据格式不正确：缺少 features / diseases');
    }
    if (!Array.isArray(raw.train) || !Array.isArray(raw.test)) {
      throw new Error('数据格式不正确：缺少 train / test');
    }

    const binaryFeatures = raw.features.map((f) => f.k);
    const labels = raw.diseases.map((d) => d.k);
    const labelName = Object.fromEntries(raw.diseases.map((d) => [d.k, d.n]));
    const featureName = Object.fromEntries(raw.features.map((f) => [f.k, f.n]));

    const allFeatures = raw.features
      .map((f) => ({ ...f }))
      .concat([
        { k: 'age', n: '年龄段', type: 'demographic', values: AGE_GROUPS.slice() },
        { k: 'sex', n: '性别', type: 'demographic', values: ['女', '男'] },
      ]);

    function decodeRows(split) {
      return raw[split].map((row, index) => {
        const [age, sexCode, labelIndex, mask] = row;
        const bits = {};
        raw.features.forEach((f, bit) => {
          bits[f.k] = (mask >> bit) & 1;
        });
        const sex = sexCode ? '男' : '女';
        const group = ageGroup(age);
        return {
          id: `${split}-${index}`,
          split,
          index,
          age,
          sexCode,
          sex,
          ageGroup: group,
          // x 是模型输入：16 个二元证据 + 两个离散人口学特征。
          x: { ...bits, age: group, sex },
          y: labels[labelIndex],
          labelIndex,
          mask,
        };
      });
    }

    return {
      meta: raw.meta,
      features: raw.features,
      diseases: raw.diseases,
      binaryFeatures,
      allFeatures,
      labels,
      labelName,
      featureName,
      ageGroups: AGE_GROUPS.slice(),
      train: decodeRows('train'),
      test: decodeRows('test'),
    };
  }

  return { AGE_GROUPS, ageGroup, decode };
});
