import folder_paths
import os

#获取目录或文件地址
def get_path(key, subdir=None, filename=None, suffix=None):
    dirs = folder_paths.get_folder_paths(key)
    outputs = None

    if filename is None:
        if subdir is None:
            outputs = dirs
        else: 
            outputs = [os.path.join(x, subdir) for x in dirs]
    else:
        if subdir is not None:
            dirs = [os.path.join(x, subdir) for x in dirs]

        dirs = [os.path.join(x, filename) for x in dirs]
        for path in dirs:
            if os.path.exists(path):
                return path
            else:
                return None

    if outputs is not None:
        outputs = [path for path in outputs if os.path.exists(path)]

    # 如果指定了 suffix，则过滤出符合后缀的路径
    if suffix is not None and outputs is not None:
        files = []
        for dir in outputs: 
            files += [os.path.join(dir, f) for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))]

        outputs = [f for f in files if f.endswith(suffix)]

    return outputs

#选择子目录
def pick_dir(basedirs, subdir):
    for dir in basedirs:
        path = os.path.join(dir, subdir)
        if(os.path.isdir(path)):
            return (dir,path)
    return (None,None)