import os
import requests
import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
import zipfile
from tqdm import tqdm
import gzip
import shutil

# 尝试导入lxml库，如果不可用则使用标准库
try:
    from lxml import etree as ET # type: ignore
    print("使用lxml库进行XML解析")
except ImportError:
    import xml.etree.ElementTree as ET
    print("使用标准库xml.etree.ElementTree进行XML解析")

# 设置随机种子确保可重复性
random.seed(42)
np.random.seed(42)

class DBLPDataLoader:
    def __init__(self, data_dir="dblp_data", subset_size=1000):
        """
        初始化DBLP数据加载器
        :param data_dir: 数据存储目录
        :param subset_size: 数据集子集大小，用于控制数据量
        """
        self.data_dir = data_dir
        self.subset_size = subset_size
        self.base_url = "https://dblp.org/xml/"
        self.xml_file = "dblp.xml.gz"
        
        # 确保数据目录存在
        os.makedirs(self.data_dir, exist_ok=True)
        
        # 数据集文件路径
        self.xml_path = os.path.join(data_dir, self.xml_file)
        self.papers_file = os.path.join(data_dir, "papers.csv")
        self.authors_file = os.path.join(data_dir, "authors.csv")
        self.conferences_file = os.path.join(data_dir, "conferences.csv")
        self.terms_file = os.path.join(data_dir, "terms.csv")
        
        # 边数据文件
        self.author_paper_file = os.path.join(data_dir, "author_paper.csv")
        self.paper_conference_file = os.path.join(data_dir, "paper_conference.csv")
        self.paper_term_file = os.path.join(data_dir, "paper_term.csv")

    def download_file(self, url, output_path):
        """下载文件并显示进度条"""
        if os.path.exists(output_path):
            print(f"文件已存在: {output_path}")
            return
        
        print(f"下载文件: {url}")
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(output_path, 'wb') as file, tqdm(
            desc=output_path,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(chunk_size=1024):
                size = file.write(data)
                bar.update(size)
        
        # 验证下载的文件
        if output_path.endswith('.gz'):
            try:
                with gzip.open(output_path, 'rb') as f:
                    f.read(1)  # 尝试读取验证文件
                print("文件验证成功")
            except Exception as e:
                print(f"文件验证失败: {e}, 重新下载...")
                os.remove(output_path)
                return self.download_file(url, output_path)

    def download_dblp_data(self):
        """下载并预处理DBLP数据集"""
        # 下载DBLP XML数据
        # self.download_file(
        #     self.base_url + self.xml_file,
        #     self.xml_path
        # )
        
        # 处理XML数据
        self._process_xml_data()
        
        # 处理术语数据
        self._process_terms()
        
        print("DBLP数据处理完成")

    def _process_xml_data(self):
        """解析DBLP XML文件并提取数据"""
        print("解析DBLP XML数据...")
        
        # 1、解压XML文件
        xml_uncompressed_path = os.path.join(self.data_dir, "dblp.xml")
        if not os.path.exists(xml_uncompressed_path):
            print(f"解压XML文件: {self.xml_path} -> {xml_uncompressed_path}")
            with gzip.open(self.xml_path, 'rb') as f_in:
                with open(xml_uncompressed_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
        else:
            print(f"解压后的XML文件已存在: {xml_uncompressed_path}")
        
        # 2、使用迭代解析避免加载整个大文件
        # 根据使用的库设置解析器参数
        if 'lxml' in ET.__name__:
            context = ET.iterparse(xml_uncompressed_path, events=("start", "end"), recover=True) # type: ignore
        else:
            context = ET.iterparse(xml_uncompressed_path, events=("start", "end"))
        
        # 3、数据收集
        papers = []
        authors = set()
        conferences = set()
        author_paper = []
        paper_conference = []
        
        # 4、提取AI关键词
        ai_keywords = {'artificial intelligence', 'machine learning', 'deep learning', 
                      'neural network', 'computer vision', 'natural language processing',
                      'reinforcement learning', 'big data', 'data mining'}
        
        # 计数器
        paper_count = 0
        
        # 5、创建ID映射
        paper_id_map = {}  # 映射原始key到数字ID
        paper_counter = 0  # 论文ID计数器
        
        print("Begin 遍历XML, 提取信息")
        # 6、遍历XML
        for event, elem in tqdm(context, desc="Processing XML"):
            if event == "end" and elem.tag in ["article", "inproceedings"]: #<article> 和 <inproceedings> 是DBLP中代表论文的元素
                # 7、限制处理数量
                if paper_count >= self.subset_size:
                    elem.clear() # 清除元素释放内存，并跳过
                    break
                
                # 8、提取论文原始key并创建数字ID
                paper_key = elem.attrib.get("key", "") # 论文的原始标识符
                if paper_key not in paper_id_map:
                    paper_id_map[paper_key] = paper_counter
                    paper_counter += 1
                paper_id = paper_id_map[paper_key]
                
                # 9、提取论文基本信息
                title = elem.findtext("title", "").strip() # 提取标题并去除空白
                year = elem.findtext("year", "")
                abstract = ""
                
                # 10、尝试获取摘要（如果有）
                ee_elem = elem.find("ee")
                if ee_elem is not None and ee_elem.text and "doi.org" in ee_elem.text:
                    abstract = f"Abstract for {title}"  # 实际应用中可尝试获取真实摘要
                
                # 11、处理作者
                paper_authors = []
                for author_elem in elem.findall("author"):
                    author_name = author_elem.text.strip()  # type: ignore
                    paper_authors.append(author_name) # 添加到当前论文的作者列表
                    authors.add(author_name)# 添加到全局作者集合（自动去重）
                    author_paper.append({ #记录作者-论文关系
                        "author_name": author_name,
                        "paper_id": paper_id
                    })
                
                # 12、提取会议/期刊信息
                venue = ""
                if elem.tag == "inproceedings": # 会议论文
                    venue = elem.findtext("booktitle", "")
                elif elem.tag == "article":
                    venue = elem.findtext("journal", "")
                
                if venue:
                    conferences.add(venue) #添加到会议集合（自动去重）
                    paper_conference.append({ #记录论文-会议关系
                        "paper_id": paper_id,
                        "venue": venue
                    })
                
                # 13、简单判断AI论文
                is_ai = any(keyword in title.lower() for keyword in ai_keywords)
                
                # 14、添加到论文列表
                papers.append({
                    "paper_id": paper_id,
                    "dblp_key": paper_key,  # 保留原始标识符
                    "title": title,
                    "abstract": abstract,
                    "year": year,
                    "authors": ", ".join(paper_authors),
                    "venue": venue,
                    "label": int(is_ai)
                })
                
                paper_count += 1
                elem.clear()
        
        print(f"----------已处理{paper_count}个论文")
        # 15、将论文列表转换为Pandas DataFram
        papers_df = pd.DataFrame(papers)
        
        # 16、为作者创建唯一ID
        author_list = list(authors) # # 从集合转为列表
        author_map = {name: idx for idx, name in enumerate(author_list)} #创建作者名称到ID的映射字典
        authors_df = pd.DataFrame({
            "author_id": range(len(author_list)),
            "name": author_list
        })
        
        # 17、为会议创建唯一ID
        conference_list = list(conferences)
        conference_map = {name: idx for idx, name in enumerate(conference_list)}
        conferences_df = pd.DataFrame({
            "conference_id": range(len(conference_list)),
            "name": conference_list
        })
        
        # 18、处理关系，处理作者-论文关系数据
        author_paper_df = pd.DataFrame(author_paper)
        author_paper_df["author_id"] = author_paper_df["author_name"].map(author_map)
        author_paper_df = author_paper_df[["author_id", "paper_id"]].drop_duplicates()
        
        # 19、处理论文-会议关系数据
        paper_conference_df = pd.DataFrame(paper_conference)
        paper_conference_df["conference_id"] = paper_conference_df["venue"].map(conference_map)
        paper_conference_df = paper_conference_df[["paper_id", "conference_id"]].dropna()
        
        # 20、划分训练集和测试集，在论文数据中添加训练/测试掩码
        papers_df['train_mask'] = False
        papers_df['test_mask'] = False
        
        #划分训练集和测试集（80%/20%）
        #     使用stratify参数保持AI相关论文的比例平衡
        train_indices, test_indices = train_test_split(
            papers_df.index, test_size=0.2, random_state=42,
            stratify=papers_df['label']
        )
        
        # 21、应用掩码标记训练集和测试集
        papers_df.loc[train_indices, 'train_mask'] = True
        papers_df.loc[test_indices, 'test_mask'] = True
        
        # 22、保存数据，保存处理后的数据到CSV文件
        papers_df[["paper_id", "dblp_key", "title", "abstract", "year", "label", "train_mask", "test_mask"]].to_csv(self.papers_file, index=False)
        authors_df.to_csv(self.authors_file, index=False)
        conferences_df.to_csv(self.conferences_file, index=False)
        author_paper_df.to_csv(self.author_paper_file, index=False)
        paper_conference_df.to_csv(self.paper_conference_file, index=False)
        
        print(f"已处理并保存论文数据: {self.papers_file}")
        print(f"已处理并保存作者数据: {self.authors_file}")
        print(f"已处理并保存会议数据: {self.conferences_file}")
        print(f"已处理并保存作者-论文关系: {self.author_paper_file}")
        print(f"已处理并保存论文-会议关系: {self.paper_conference_file}")

    def _process_terms(self):
        """从论文标题和摘要中提取术语作为术语节点"""
        # 1、检查论文数据文件是否存在
        if not os.path.exists(self.papers_file):
            raise FileNotFoundError("论文数据不存在，请先处理论文数据")
        # 2、读取论文数据文件
        papers_df = pd.read_csv(self.papers_file)
        
        #  导入CountVectorizer类（用于文本特征提取）
        from sklearn.feature_extraction.text import CountVectorizer
        
        # 3、创建新的文本列
        papers_df['text'] = papers_df['title'] + ' ' + papers_df['abstract']
        papers_df['text'] = papers_df['text'].fillna('')
        
        # 4、初始化CountVectorizer对象
        vectorizer = CountVectorizer(max_features=500, stop_words='english')

        vectorizer.fit(papers_df['text'])
        
        # 5、兼容不同版本的scikit-learn
        try:
            # 新版本方法
            terms = vectorizer.get_feature_names_out()
        except AttributeError:
            # 旧版本方法
            terms = vectorizer.get_feature_names() # pyright: ignore[reportAttributeAccessIssue]
        
        # 6、创建术语数据框（term_id: 为每个术语分配唯一ID（从0开始）， term: 术语本身）
        terms_df = pd.DataFrame({
            'term_id': range(len(terms)),
            'term': terms
        })
        
        # 7、初始化列表，用于存储论文-术语关系
        paper_terms = []

        for i, row in papers_df.iterrows():
            if row['text']:
                # 8、将当前论文的文本转换为词频向量，并找出词频>0的术语索引
                doc_terms = vectorizer.transform([row['text']]).toarray()[0]
                term_indices = np.where(doc_terms > 0)[0]
                
                # 限制每篇论文关联的术语数量（最多5个）
                selected_terms = random.sample(term_indices.tolist(), min(5, len(term_indices))) if len(term_indices) > 0 else []
                
                # 9、为每个选中的术语创建论文-术语关系
                for term_id in selected_terms:
                    paper_terms.append({
                        'paper_id': row['paper_id'],
                        'term_id': term_id
                    })
        
        # 10、保存术语数据到CSV文件，将论文-术语关系列表转换为DataFrame并保存到CSV文
        terms_df.to_csv(self.terms_file, index=False)
        pd.DataFrame(paper_terms).to_csv(self.paper_term_file, index=False)
        print(f"已处理并保存术语数据: {self.terms_file}")

    def load_data(self):
        """加载处理好的节点和边数据"""
        # 如果数据不存在则下载并处理
        if not all([
            os.path.exists(f) for f in [
                self.papers_file, self.authors_file, self.conferences_file,
                self.terms_file, self.author_paper_file, self.paper_conference_file,
                self.paper_term_file
            ]
        ]):
            self.download_dblp_data()
        
        # 加载节点数据
        papers = pd.read_csv(self.papers_file)
        authors = pd.read_csv(self.authors_file)
        conferences = pd.read_csv(self.conferences_file)
        terms = pd.read_csv(self.terms_file)
        
        # 加载边数据
        author_paper = pd.read_csv(self.author_paper_file)
        paper_conference = pd.read_csv(self.paper_conference_file)
        paper_term = pd.read_csv(self.paper_term_file)
        
        # 确保所有ID都是整数类型
        papers['paper_id'] = papers['paper_id'].astype(int)
        authors['author_id'] = authors['author_id'].astype(int)
        conferences['conference_id'] = conferences['conference_id'].astype(int)
        terms['term_id'] = terms['term_id'].astype(int)
        
        author_paper['author_id'] = author_paper['author_id'].astype(int)
        author_paper['paper_id'] = author_paper['paper_id'].astype(int)
        paper_conference['paper_id'] = paper_conference['paper_id'].astype(int)
        paper_conference['conference_id'] = paper_conference['conference_id'].astype(int)
        paper_term['paper_id'] = paper_term['paper_id'].astype(int)
        paper_term['term_id'] = paper_term['term_id'].astype(int)
        
        # 组织节点和边数据
        nodes = {
            'papers': papers,
            'authors': authors,
            'conferences': conferences,
            'terms': terms
        }
        
        edges = {
            'author_paper': author_paper,  # 作者-论文 关系
            'paper_conference': paper_conference,  # 论文-会议 关系
            'paper_term': paper_term  # 论文-术语 关系
        }
        
        print("数据加载完成:")
        print(f"  论文数量: {len(papers)}")
        print(f"  作者数量: {len(authors)}")
        print(f"  会议数量: {len(conferences)}")
        print(f"  术语数量: {len(terms)}")
        print(f"  作者-论文关系数量: {len(author_paper)}")
        print(f"  论文-会议关系数量: {len(paper_conference)}")
        print(f"  论文-术语关系数量: {len(paper_term)}")
        
        return nodes, edges

if __name__ == "__main__":
    # 测试数据加载器
    loader = DBLPDataLoader(subset_size=5000)
    nodes, edges = loader.load_data()