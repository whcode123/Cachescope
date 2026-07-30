# CacheScope

[English](README.md)

CacheScope 将模型服务商原生的缓存前缀反馈提供给同一智能体轨迹中的下一次记忆决策。它不训练模型、不替换智能体策略、不增加智能体可调用工具，也不改写宿主智能体提出的记忆内容。

本项目包含：

- 能够区分遥测缺失与缓存未命中的服务商用量归一化器；
- 固定、只读的缓存状态渲染器；
- 保守的服务商成本判据；
- 在保持宿主策略逻辑 Todo 快照不变的前提下调整物理写入位置的安全记忆边界；
- 位于 `integrations/opencode/` 的分层 OpenCode 集成；以及
- 无需连接模型服务商即可运行的单元测试。

## 一步理解方法

模型调用 `t` 完成后，CacheScope 将其缓存用量归一化为不可变报告。在 `t + 1` 的记忆决策之前，该报告会被放入固定的尾部只读区域。如果宿主智能体提出的是非紧急、仅涉及状态的更新，并且保守成本判据为正，CacheScope 可以将新的逻辑快照暂存于运行时尾部。语义变化、终止状态更新、无效遥测以及成本判据非正的更新都会立即写入。

## 安装与测试

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Python 核心仅使用标准库。测试套件不会发起网络请求，也不需要任何凭据。

## 最小示例

```bash
python examples/minimal_todo.py
```

该示例仅在本地构造合成的服务商用量数据并输出一次写入位置决策，不会连接任何模型服务商。

## OpenCode 集成

`integrations/opencode/cachescope.ts` 是集成入口。实现由三个本地层组成：

1. `deferred_persistence.ts` 捕获原生 Todo 更新提议，并保持其逻辑可见性；
2. `bounded_persistence.ts` 强制执行有限的释放边界；
3. `cachescope.ts` 应用服务商成本判据。

将 `CACHESCOPE_RUNTIME_DIR` 设置为当前运行独占的全新绝对目录，并将 `CACHESCOPE_CACHE_NAMESPACE` 设置为符合 `ns_[0-9a-f]{12}` 格式的不透明值。复制集成代码时应同时复制三个 TypeScript 文件，以保持相对导入关系完整。该集成不读取凭据，也不包含任何服务商端点。

运行时目录可能包含任务文本、调用标识符以及执行过程中生成的哈希。请将其视为私有运行数据，不要提交到版本控制系统。

## 开源范围

本项目仅包含 CacheScope 方法及其集成代码，不包含基准测试镜像、实验轨迹、服务商响应、论文源文件、机器相关配置、凭据或内部科研状态文件。

## 许可证

本项目采用 Apache License 2.0，详见 `LICENSE` 和 `NOTICE`。
