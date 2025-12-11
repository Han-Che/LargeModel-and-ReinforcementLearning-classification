from playwright.sync_api import sync_playwright
import pandas as pd
import time
import json

def crawl_zhihu_question(question_url, save_path="zhihu_question_data.csv"):
    question_data = []
    answer_data = []
    user_data = []
    
    with sync_playwright() as p:
        # 启动浏览器（模拟真人操作，降低反爬风险）
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36"
        )
        page = context.new_page()
        
        # 访问目标问题页
        page.goto(question_url)
        time.sleep(5)  # 等待页面初始化
        
        # ========== 提取「问题元信息」 ==========
        question_id = question_url.split("/")[-1]  # 从URL中解析问题ID
        try:
            # 问题标题
            title = page.query_selector(".QuestionHeader-title").inner_text()
            # 问题描述
            desc = page.query_selector(".RichContent-inner").inner_text() if page.query_selector(".RichContent-inner") else ""
            # 话题标签
            tags = [tag.inner_text() for tag in page.query_selector_all(".Tag-content")]
            # 浏览量（从页面脚本中提取，需解析JSON）
            view_script = page.query_selector("script#js-initialData").inner_text()
            initial_data = json.loads(view_script)
            view_count = initial_data["initialState"]["entities"]["questions"][question_id]["visitCount"]
            # 发布时间
            create_time = initial_data["initialState"]["entities"]["questions"][question_id]["created"]
            
            question_data.append({
                "question_id": question_id,
                "title": title,
                "description": desc,
                "tags": ",".join(tags),
                "view_count": view_count,
                "create_time": create_time
            })
        except Exception as e:
            print(f"提取问题信息失败：{e}")
        
        # ========== 提取「回答列表」（处理分页加载） ==========
        # 滚动页面加载更多回答（知乎默认只显示前20条左右）
        for _ in range(5):  # 滚动5次，可根据实际回答数调整
            page.mouse.wheel(0, 2000)
            time.sleep(2)
        
        # 定位所有回答项
        answer_elements = page.query_selector_all(".List-item[data-type='answer']")
        for elem in answer_elements:
            try:
                # 回答ID（从data-zop属性解析）
                zop_data = elem.get_attribute("data-zop")
                aid = json.loads(zop_data)["aid"] if zop_data else ""
                # 回答内容
                content = elem.query_selector(".RichContent-inner").inner_text()
                # 互动数据（点赞、评论）
                vote = elem.query_selector(".VoteButton--up").inner_text() if elem.query_selector(".VoteButton--up") else "0"
                comment = elem.query_selector(".CommentButton-count").inner_text() if elem.query_selector(".CommentButton-count") else "0"
                # 所属用户
                user_elem = elem.query_selector(".AuthorInfo-head .UserLink")
                user_name = user_elem.inner_text() if user_elem else ""
                user_url = user_elem.get_attribute("href") if user_elem else ""
                user_id = user_url.split("/")[-1] if user_url else ""
                
                answer_data.append({
                    "answer_id": aid,
                    "question_id": question_id,
                    "user_id": user_id,
                    "content": content,
                    "vote_count": vote,
                    "comment_count": comment,
                    "user_name": user_name,
                    "user_url": user_url
                })
                
                # 提取用户信息（如需更详细的用户特征，可后续单独爬取）
                if user_id not in [u["user_id"] for u in user_data]:
                    user_data.append({
                        "user_id": user_id,
                        "user_name": user_name,
                        "user_url": user_url
                    })
            except Exception as e:
                print(f"提取回答 {aid} 失败：{e}")
        
        # 关闭浏览器
        browser.close()
    
    # 保存数据到CSV
    pd.DataFrame(question_data).to_csv(f"question_{question_id}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(answer_data).to_csv(f"answers_{question_id}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(user_data).to_csv(f"users_{question_id}.csv", index=False, encoding="utf-8-sig")
    print(f"已完成爬取，共获取 {len(answer_data)} 条回答")

# 调用函数：爬取目标问题
target_url = "https://www.zhihu.com/question/1893367468057159075"
crawl_zhihu_question(target_url)