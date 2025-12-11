from DrissionPage import ChromiumPage
from DataRecorder import Recorder
import json

# 0、保存爬取的数据
r = Recorder('zhihudata2.xlsx')
r.add_data(['user_name', 'voteup_count', 'comment_count', 'created_time', 'content', '\n'])
r.record() #record是将提交的数据写入文件

# 1、获取网页数据
page = ChromiumPage()
page.get('https://www.zhihu.com/question/596543159/answers/updated')
# 下面是获取页面中的所有回答数据：但是这是从第6个回答开始的；前5个回答不在feeds中，在https://www.zhihu.com/question/596543159/answers/updated中
# 开启数据包的监听：https://www.zhihu.com/api/v4/questions/596543159/feeds?
page.listen.start('/api/v4/questions/596543159/feeds')
# 先提取出5*50个回答
for i in range(50):  
    # 滚动到页面的最下方，把所有回答加载
    page.scroll.to_bottom()
    # 等待前面监听的feeds有信息
    resp = page.listen.wait()
    # 提取回答的：user_name、点赞数、评论数、发布时间、内容
    if isinstance(resp.response.body, str): # type: ignore
        json_data = json.loads(resp.response.body) # type: ignore
    else:
        json_data = resp.response.body # type: ignore
    data_list = json_data['data']
    for data in data_list:
        user_name = data['target']['author']['name']
        voteup_count = data['target']['voteup_count']
        comment_count = data['target']['comment_count']
        created_time = data['target']['created_time']
        content = data['target']['content']
        print(user_name, voteup_count, comment_count, created_time, content, '\n')

        # 2、保存数据
        r.add_data([user_name, voteup_count, comment_count, created_time, content, '\n'])
        r.record()

