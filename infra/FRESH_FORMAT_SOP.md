# 格式化重建 SOP — 从裸机到全栈在跑

重装系统(或换盘格式化)后,把 nous-engine 带回「全栈在跑」的标准流程。
核心工具是 **`infra/bootstrap.sh`** 编排器(设计见
`docs/superpowers/specs/2026-06-23-fresh-format-bootstrap-design.md`)。

## 生产目录

systemd 从 `/media/heygo/program/apps/nous-engine/server` 运行后端。
开发使用独立克隆，见 [生产目录布局](PROD_CHECKOUT.md)。

```bash
prod=/media/heygo/program/apps/nous-engine/server
mkdir -p "${prod%/*}"
git clone https://github.com/iocrazy/nous-engine.git "$prod"
cd "$prod"
touch .nous-production
./infra/bootstrap.sh --check
sudo ./infra/bootstrap.sh
```

首次生成 `.env` 后，补齐生产配置并重新运行。恢复数据库时可用
`sudo ./infra/bootstrap.sh --restore /path/to/nous_engine.dump`。

## OS 层(bootstrap 不代装,只 `--check` 报缺)

格式化后先就位这些,bootstrap 才能接手:

- **NVIDIA 驱动 + CUDA**:`nvidia-smi` 能列出 3 张卡。注意 PRO 6000 Blackwell GSP
  固件 bug —— boot 不要常驻大模型,显示器**别接 GPU0 以外**的逻辑见
  `hardware.yaml` 注释与 GSP 缓解留档(#604)。
- **大盘挂载**:`/media/heygo/Program`(模型权重 + DB 备份落此盘)。
- **基础 CLI**:`git curl openssl`,以及 `uv`(Python)、`node`/`npm`(前端)。
- **systemd**(发行版自带)。

## 机器特定 secret(bootstrap 不伪造,必须人工带入)

这些无法 commit、无法脚本生成,bootstrap 检测到缺会标「需人工」并指源:

- **`backend/.env` 的 `DATABASE_URL` 密码** 等机器特定值 —— 从 `.env.example` 起后人工填。
  admin secret(`ADMIN_PASSWORD`/`ADMIN_SESSION_SECRET`)bootstrap 会用
  `gen-admin-secrets.sh` 自动补缺。
- **DB 数据** —— 靠最近一次 `nous-engine-dbbackup` 的 dump,`--restore <dump>` 恢复;不传则
  建空库,backend 首启 `create_all` 自建 schema(单管理员、无 alembic)。
- **模型权重** —— 在大盘、不入 git。格式化若保留大盘则无需重下。

## bootstrap 阶段一览

`sudo ./infra/bootstrap.sh` 依次跑(每段幂等,已就位即跳过):

| 阶段 | 做什么 | 权限 |
|---|---|---|
| preflight | OS/盘/驱动/CLI 体检(只读) | 任意 |
| secrets   | `.env`(模板+admin secret) | root |
| db        | apt 装 pg17(自动加 PGDG 源)+ 建 role/库 + 可选 `--restore` | root |
| deps      | 后端依赖及独立 vLLM 运行时 | 真实用户(非 root) |
| build     | 前端 `npm ci` + `npm run build` | 真实用户 |
| checkout  | 独立生产克隆和生产标记 | 真实用户 |
| services  | `install.sh`(单元+enginectl+sudoers+enable)+ healthz 自检 | root |

单独重跑某段:`sudo ./infra/bootstrap.sh --stage db`。

## 验收

```bash
./infra/bootstrap.sh --check                       # 应全 OK
systemctl is-active nous-engine-backend nous-engine-status
curl -s --noproxy '*' http://127.0.0.1:8000/healthz     # {"status":"ok"}
enginectl status                                     # 全栈一览
```
