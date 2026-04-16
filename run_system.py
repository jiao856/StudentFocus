# 运行系统并保存结果到文件
import subprocess
import time

# 运行主程序
cmd = ['python', 'main.py', '--source', 'test1.mp4', '--display', '--device', 'cuda']

print('启动系统...')
try:
    # 运行命令并捕获输出
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    
    # 保存输出到文件
    with open('system_output.txt', 'w', encoding='utf-8') as f:
        f.write('STDOUT:\n')
        f.write(result.stdout)
        f.write('\nSTDERR:\n')
        f.write(result.stderr)
    
    print('系统运行完成，结果已保存到 system_output.txt')
    
except subprocess.TimeoutExpired:
    print('系统运行超时')
except Exception as e:
    print(f'运行失败: {e}')
