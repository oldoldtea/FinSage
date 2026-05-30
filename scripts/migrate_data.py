#!/usr/bin/env python3
"""旧数据迁移脚本。

检测 ~/.cache/finsage/ 中的旧数据，提示并迁移到新的 ./data/ 目录。
"""

import shutil
import sys
from pathlib import Path


def main():
    old_dir = Path.home() / ".cache/finsage"
    new_dir = Path("./data").resolve()

    if not old_dir.exists():
        print("✅ 未发现旧数据目录 (~/.cache/finsage)，无需迁移")
        return 0

    old_files = list(old_dir.iterdir())
    if not old_files:
        print("✅ 旧数据目录为空，无需迁移")
        return 0

    print(f"📦 发现旧数据目录: {old_dir}")
    print(f"   包含 {len(old_files)} 个文件/目录:")
    for f in old_files:
        size = f.stat().st_size if f.is_file() else "<dir>"
        print(f"   - {f.name} ({size})")

    print(f"\n🎯 目标目录: {new_dir}")

    if new_dir.exists() and any(new_dir.iterdir()):
        print("⚠️  目标目录已存在数据，继续迁移可能导致冲突")

    confirm = input("\n是否迁移旧数据到新目录? [y/N]: ").strip().lower()
    if confirm != "y":
        print("已取消迁移")
        return 0

    new_dir.mkdir(parents=True, exist_ok=True)

    migrated = 0
    for src in old_dir.iterdir():
        dest = new_dir / src.name
        if dest.exists():
            print(f"   跳过（已存在）: {src.name}")
            continue
        try:
            if src.is_dir():
                shutil.copytree(src, dest)
            else:
                shutil.copy2(src, dest)
            print(f"   ✅ 已迁移: {src.name}")
            migrated += 1
        except Exception as e:
            print(f"   ❌ 迁移失败: {src.name} - {e}")

    print(f"\n🎉 迁移完成: {migrated}/{len(old_files)} 个文件/目录")
    print(f"   新数据位置: {new_dir}")
    print(f"\n💡 提示: 旧数据仍保留在 {old_dir}，确认无误后可手动删除")
    return 0


if __name__ == "__main__":
    sys.exit(main())
