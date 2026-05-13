from pycrawlers import huggingface
# 实例化类
hg = huggingface()

urls = ['https://huggingface.co/imgeorgiev/pwm/tree/main/dflex/data']
            
# 批量下载
# 默认保存位置在当前脚本所在文件夹 ./
#hg.get_batch_data(urls)

# 自定义下载位置
paths = ['/media/levi/Singe4linux/data']
hg.get_batch_data(urls, paths)
 