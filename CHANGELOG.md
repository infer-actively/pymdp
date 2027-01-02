# Changelog

## [1.0.7](https://github.com/infer-actively/pymdp/compare/v1.0.6...v1.0.7) (2027-01-02)


### Bug Fixes

* **inference:** restore the historical MMP wrapper ([#507](https://github.com/infer-actively/pymdp/issues/507)) ([cef7aab](https://github.com/infer-actively/pymdp/commit/cef7aabc0545c7606c1582753fb361f96c9c758f))


### Documentation

* clarify the legacy backend exclusion in coverage reports ([#508](https://github.com/infer-actively/pymdp/issues/508)) ([53cd278](https://github.com/infer-actively/pymdp/commit/53cd278c958215f563b80da1476904b38f135393))
* **control:** clarify observation preference scores ([#506](https://github.com/infer-actively/pymdp/issues/506)) ([b61eb40](https://github.com/infer-actively/pymdp/commit/b61eb40b5c1fad5b4bfe08e6c911e13e4c2aeaec))
* repair legacy inference reference links ([#502](https://github.com/infer-actively/pymdp/issues/502)) ([e48076d](https://github.com/infer-actively/pymdp/commit/e48076d6fbbd0510f3a78aee2c90f31e9f8b313d))

## [1.0.6](https://github.com/infer-actively/pymdp/compare/v1.0.5...v1.0.6) (2026-12-31)


### Bug Fixes

* **inference:** guard reverse conditionals for unreachable OVF states ([#509](https://github.com/infer-actively/pymdp/issues/509)) ([b342592](https://github.com/infer-actively/pymdp/commit/b3425924c53d6e0b6a3e5f671c5191eef28109b8))
* **packaging:** declare SciPy as a runtime dependency ([#510](https://github.com/infer-actively/pymdp/issues/510)) ([a327f11](https://github.com/infer-actively/pymdp/commit/a327f11781336999cbcbde7c2b7df5e0d6f91820))
* **planning:** exclude padded branches from policy probabilities ([#504](https://github.com/infer-actively/pymdp/issues/504)) ([306ce50](https://github.com/infer-actively/pymdp/commit/306ce5026f9fb07ae817147d5988a5a7b75e2597))


### Performance

* **maths:** speed up spm_MDP_G -- 49.9% faster policy evaluation ([#462](https://github.com/infer-actively/pymdp/issues/462)) ([16e8ded](https://github.com/infer-actively/pymdp/commit/16e8dedcef5b1e2333c26375e526c595241f675d))


### Documentation

* **install:** document Intel macOS setup limits ([#500](https://github.com/infer-actively/pymdp/issues/500)) ([cb5820d](https://github.com/infer-actively/pymdp/commit/cb5820d35616c4715b43b9305287f934a7e19d00))
* mark the NumPy legacy backend as unsupported ([#498](https://github.com/infer-actively/pymdp/issues/498)) ([744bb2a](https://github.com/infer-actively/pymdp/commit/744bb2a7cc2f6251df805e8ead7f013dee3799ca))

## [1.0.5](https://github.com/infer-actively/pymdp/compare/v1.0.4...v1.0.5) (2026-11-07)


### Bug Fixes

* **agent:** preserve action axis without extra expansion for empty B_action_dependencies ([#455](https://github.com/infer-actively/pymdp/issues/455)) ([fb214bf](https://github.com/infer-actively/pymdp/commit/fb214bf089fc3eba63c157349209f3fa217739a4))
* batch multiaction_probabilities in marginal sampling mode ([#456](https://github.com/infer-actively/pymdp/issues/456)) ([3a6dcf2](https://github.com/infer-actively/pymdp/commit/3a6dcf2bc6aced4a1b1b9ae5f4a4557bbb95935a))
* **control:** draw each stochastic control factor with its own key ([#460](https://github.com/infer-actively/pymdp/issues/460)) ([fe26f83](https://github.com/infer-actively/pymdp/commit/fe26f8393976afdec07f4d72631954b7f52179df)), closes [#430](https://github.com/infer-actively/pymdp/issues/430)
* **graph_worlds:** reject partial or mismatched batch locations ([#459](https://github.com/infer-actively/pymdp/issues/459)) ([c8be101](https://github.com/infer-actively/pymdp/commit/c8be101c75b9531813de5e6b1b7141ea633a29e7))
* **learning:** keep structural zeros out of Dirichlet expectations ([#458](https://github.com/infer-actively/pymdp/issues/458)) ([9e35af2](https://github.com/infer-actively/pymdp/commit/9e35af2b33b95c4b1e734ea88cf4a26a1db66612))
* **planning:** remove the broken standalone rollout from planning/mcts.py ([#457](https://github.com/infer-actively/pymdp/issues/457)) ([b838758](https://github.com/infer-actively/pymdp/commit/b838758ef4ed45f161b59fe98a7fd06a8f7cfb2d))
* squeeze only axis 0 in dot_likelihood to prevent shape mismatch ([#405](https://github.com/infer-actively/pymdp/issues/405)) ([057841d](https://github.com/infer-actively/pymdp/commit/057841d79e3c37effadf219ed4eadef4f3992bc4)), closes [#171](https://github.com/infer-actively/pymdp/issues/171)
* warn when flattened B action dependencies conflict with sampling_mode ([#451](https://github.com/infer-actively/pymdp/issues/451)) ([0f95fcc](https://github.com/infer-actively/pymdp/commit/0f95fcc1e296cb1fee5e4a77f4e4ab2a700ecbbc))


### Dependencies

* drop the jax/jaxlib &lt;0.11.1 upper bound ([#461](https://github.com/infer-actively/pymdp/issues/461)) ([423ea4d](https://github.com/infer-actively/pymdp/commit/423ea4defe164f9f2855383fc59ee06566bb37c8))

## [1.0.4](https://github.com/infer-actively/pymdp/compare/v1.0.3...v1.0.4) (2026-08-21)


### Bug Fixes

* **agent:** back Policies with a hashable tuple ([#416](https://github.com/infer-actively/pymdp/issues/416)) ([e690426](https://github.com/infer-actively/pymdp/commit/e690426181e10ab5b6713ba3114906e45146b477))
* **maths:** eliminate cancellation error in exact parameter info-gain weight ([#415](https://github.com/infer-actively/pymdp/issues/415)) ([dec6c83](https://github.com/infer-actively/pymdp/commit/dec6c83de85eda1054489e4967e86489aadc06c9))
* label lists on multiple axes select blocks instead of diagonals ([#442](https://github.com/infer-actively/pymdp/issues/442)) ([4579c9b](https://github.com/infer-actively/pymdp/commit/4579c9b09bc11230431f415747fde0efb3ed39d9))


### Dependencies

* fix ruff version and make local dev setup match CI ([#441](https://github.com/infer-actively/pymdp/issues/441)) ([c19fa9e](https://github.com/infer-actively/pymdp/commit/c19fa9e2607a5138ebd8987fb31e8ee07b6d878a))
* pin jax/jaxlib &lt;0.11.1 pending numpyro fix ([#448](https://github.com/infer-actively/pymdp/issues/448)) ([d16daf6](https://github.com/infer-actively/pymdp/commit/d16daf6c25cfbc25c5d54393099215132a8a15de))

## [1.0.3](https://github.com/infer-actively/pymdp/compare/v1.0.2...v1.0.3) (2026-06-08)


### Documentation

* **notebooks:** add colab badge and install cell to other notebooks ([#407](https://github.com/infer-actively/pymdp/issues/407)) ([c9f8ef9](https://github.com/infer-actively/pymdp/commit/c9f8ef9f8ba9b1f163f66cb4009918510fef9222))
* **notebooks:** add google colab badge and install cell to model construction notebook ([#406](https://github.com/infer-actively/pymdp/issues/406)) ([be658c2](https://github.com/infer-actively/pymdp/commit/be658c2f949586520a7c8c005533a4944fd7e5b6))
* remove legacy docs folder ([#409](https://github.com/infer-actively/pymdp/issues/409)) ([57b09cf](https://github.com/infer-actively/pymdp/commit/57b09cf48ceacff972f710718fc58334b42badf5))

## [1.0.2](https://github.com/infer-actively/pymdp/compare/v1.0.1...v1.0.2) (2026-05-07)


### Dependencies

* unpin jax/jaxlib now that numpyro 0.21.0 ships fix ([#404](https://github.com/infer-actively/pymdp/issues/404)) ([5491979](https://github.com/infer-actively/pymdp/commit/54919795d51f277b190c71ca98d6ae83b7f6fbf8))


### Documentation

* **contributing:** fix release-trigger table and document cadence ([#403](https://github.com/infer-actively/pymdp/issues/403)) ([66226ea](https://github.com/infer-actively/pymdp/commit/66226eadf1515d5e1a0dff263f663ee7adb90def))
* **notebooks:** render math in mkdocs-jupyter notebooks ([#400](https://github.com/infer-actively/pymdp/issues/400)) ([23c29ed](https://github.com/infer-actively/pymdp/commit/23c29ed55cf76aa1baf5461be5214a18287b70b7))

## [1.0.1](https://github.com/infer-actively/pymdp/compare/v1.0.0...v1.0.1) (2026-04-28)


### Bug Fixes

* **maths:** clip y in stable_cross_entropy to prevent NaN/-inf ([9709f91](https://github.com/infer-actively/pymdp/commit/9709f919ac6814e537c6d337180e5ed26f045908)), closes [#394](https://github.com/infer-actively/pymdp/issues/394)
* replace mutable default `shape=[2,2]` with `None` guard in grid_worlds.py ([f1df9ed](https://github.com/infer-actively/pymdp/commit/f1df9ed5517f57069fdc27529816fc60d51a4f96)), closes [#392](https://github.com/infer-actively/pymdp/issues/392)


### Dependencies

* mirror jax/jaxlib &lt;0.10 pin in setup.cfg ([47604ec](https://github.com/infer-actively/pymdp/commit/47604ec41e20dbcb59cae7704a76f8412c8d849e))
* pin jax/jaxlib &lt;0.10 pending numpyro fix ([0c2a821](https://github.com/infer-actively/pymdp/commit/0c2a821d4a6b107a310db279119d162c849f0675))


### Documentation

* make examples notebooks the single source of truth ([3c58d8f](https://github.com/infer-actively/pymdp/commit/3c58d8f173dcd03d98e49925bf5bede5588b11e5))
* **notebook:** fix center_left preference comment in model construction tutorial ([9050c02](https://github.com/infer-actively/pymdp/commit/9050c02e33948bc18726acf110ab16c58359a1e7))
* refresh PyPI badge for 1.0.0 [skip ci] ([1c8e99f](https://github.com/infer-actively/pymdp/commit/1c8e99f46a8a2bddb9395fd865667794393c2421))
