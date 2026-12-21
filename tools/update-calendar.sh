#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "$0")/../../.."
export PATH="/usr/local/go/bin:$PATH" GOTOOLCHAIN=local GOWORK=off
module=github.com/6tail/lunar-go
name=autochat
binary=bin/$name

log() {
    printf '[calendar] %s\n' "$*"
}

version() {
    go version -m "$1" | awk -v module="$module" '$1 == "dep" && $2 == module {print $3}'
}

work=
cleanup() {
    local status=$?
    trap - EXIT TERM INT
    if [[ -n $work ]]; then
        # 二进制最后发布。若之前中断，恢复已替换的模块文件。
        if [[ -e $work/ready && -e $work/$name ]]; then
            for file in go.mod go.sum; do
                if [[ ! $file -ef $work/original.$file ]]; then
                    mv -f -- "$work/original.$file" "$file"
                fi
            done
        fi
        rm -rf -- "$work"
    fi
    if (( status != 0 )); then
        log "更新失败（退出码 $status），继续启动现有程序"
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

exec 9<.
flock -n 9 || { log '已有更新正在运行，跳过'; exit 0; }
current=$(version "./$binary")
log "当前版本 $current，检查更新"
latest=$(timeout -k 1s 5s go list -m -f '{{.Version}}' "$module@latest")
release='^v[0-9]+[.][0-9]+[.][0-9]+$'
if [[ ! $current =~ $release || ! $latest =~ $release ]]; then
    log '无法确认稳定版本，跳过更新'
    exit 1
fi
if [[ $current == "$latest" ]] || ! printf '%s\n' "$current" "$latest" | sort -V -C; then
    log "未发现更高版本（上游 $latest）"
    exit 0
fi

log "升级 $current -> $latest"
work=$(mktemp -d ./.calendar.XXXXXXXX)
for file in go.mod go.sum; do
    ln "$file" "$work/original.$file"
    cp "$file" "$work/$file"
done
mod=$work/go.mod
go mod edit -modfile="$mod" -require="$module@$latest"
go mod download -modfile="$mod" "$module"
go build -buildvcs=false -mod=readonly -modfile="$mod" -o "$work/$name" ./cmd/autochat
if [[ $(version "$work/$name") != "$latest" ]]; then
    log '编译产物中的日历版本与目标不符'
    exit 1
fi
# 只允许日历依赖变化，包括构建时实际链接的间接依赖。
dependencies() {
    go version -m "$1" | awk -v module="$module" '$1 == "dep" && $2 != module {print $2, $3, $4}'
}
dependencies "./$binary" > "$work/current.deps"
dependencies "$work/$name" > "$work/new.deps"
if ! cmp -s "$work/current.deps" "$work/new.deps"; then
    log '其他依赖发生变化，取消升级'
    exit 1
fi
touch "$work/ready"
mv -f -- "$work/go.sum" go.sum
mv -f -- "$mod" go.mod
mkdir -p -- bin
mv -f -- "$work/$name" "$binary"
log "已更新至 $latest，耗时 ${SECONDS} 秒"
