import os, sys, subprocess, importlib, inspect, traceback

version   = 'v1.0-trainval'
data_path = '/data/nuScenes'
save_path = 'data/nuscenes'
max_sweeps= 10

def try_import_call():
    mod = importlib.import_module('pcdet.datasets.nuscenes.nuscenes_dataset')
    # 1) 直接函数
    if hasattr(mod, 'create_nuscenes_infos'):
        print('[TRY] create_nuscenes_infos(...) function')
        mod.create_nuscenes_infos(version=version, data_path=data_path, save_path=save_path, max_sweeps=max_sweeps)
        return True
    # 2) 类方法（某些版本把函数挂到类上）
    for name in dir(mod):
        obj = getattr(mod, name)
        if inspect.isclass(obj) and hasattr(obj, 'create_nuscenes_infos') and callable(getattr(obj,'create_nuscenes_infos')):
            print(f'[TRY] {name}.create_nuscenes_infos(...) classmethod')
            obj.create_nuscenes_infos(version=version, data_path=data_path, save_path=save_path, max_sweeps=max_sweeps)
            return True
    return False

def try_module_cli():
    # 某些版本支持 --func/--version，但不接受 data_path/save_path；先试最小参数
    cmd = [sys.executable, '-m', 'pcdet.datasets.nuscenes.nuscenes_dataset',
           '--func', 'create_nuscenes_infos', '--version', version]
    print('[TRY]', ' '.join(cmd))
    return subprocess.call(cmd) == 0

def try_create_data_py():
    # 经典入口：tools/create_data.py
    # 不同分支参数名略有不同，这里同时试两套
    cands = [
        [sys.executable, 'tools/create_data.py', '--dataset', 'nuscenes',
         '--root_path', data_path, '--version', version, '--max_sweeps', str(max_sweeps), '--save_dir', save_path],
        [sys.executable, 'tools/create_data.py', 'nuscenes',
         '--root_path', data_path, '--version', version, '--max_sweeps', str(max_sweeps), '--save_dir', save_path],
    ]
    for cmd in cands:
        print('[TRY]', ' '.join(cmd))
        if subprocess.call(cmd) == 0:
            return True
    return False

if __name__ == '__main__':
    ok = False
    try:
        ok = try_import_call()
    except Exception as e:
        print('[WARN] import-call failed:\n', traceback.format_exc())
    if not ok:
        try:
            ok = try_module_cli()
        except Exception as e:
            print('[WARN] module-cli failed:\n', traceback.format_exc())
    if not ok:
        ok = try_create_data_py()
    if not ok:
        print('[ERR] All attempts failed. Please paste the logs above to me.')
        sys.exit(1)
    print('[OK] infos generated under', save_path)
