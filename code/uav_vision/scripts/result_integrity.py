"""Coordinate readers with cache writers/migration; report vanished inputs clearly."""
from contextlib import contextmanager
import fcntl
from ..layout import result_path


@contextmanager
def phase_read_lock(output):
    output=result_path(output)
    if not output.is_dir():
        raise RuntimeError(f'验收/OOF 源目录缺失：{output}。请重新启动 run_start.sh 重建缺失工作数据；已有检测和主深度头会复用。')
    try:
        with (output/'.phase15.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f'源运行仍在写入或迁移，请完成后再导出：{output}') from None
            yield output
    except FileNotFoundError as error:
        raise RuntimeError(f'导出依赖文件已消失：{error.filename}。工作缓存必须保留到导出完成；请重新启动 run_start.sh 检查并恢复。') from error
