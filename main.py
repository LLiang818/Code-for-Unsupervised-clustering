from langchain_zhipu import ChatZhipuAI, ZhipuAIEmbeddings
from unit.tools import load_and_split_text, html2markdown
import os
from tqdm import tqdm
from langchain_community.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser

from langchain.chains import LLMChain

from config import api_key, tasks_list, chunk_size, overlap
import time
import jsonlines
import io
import random

os.environ["ZHIPUAI_API_KEY"] = api_key

if __name__ == "__main__":
    # initialize LLM
    llm = ChatZhipuAI()

    # load tasks and initialize LLMChain
    task_for_llm = []
    for t in tasks_list:
        parser = PydanticOutputParser(pydantic_object=t["pydantic_object"])
        prompt = PromptTemplate(
            template=t["question_prompt"],
            input_variables=["paper_part"],
            partial_variables={
                "format_instructions": parser.get_format_instructions().encode('utf-8').decode('unicode-escape')}
        )
        task_for_llm.append(
            {
                "task_name": t["task_name"],
                "top_n": t["top_n"],
                "parser": parser,
                "search_query": t["search_query"],
                "question_prompt": prompt,
                "task_chain": LLMChain(llm=llm, prompt=prompt)
            }
        )

    # get files address
    dir = r'.\data'
    files = os.listdir(dir)
    files = [file for file in files if file.endswith('.html')]

    result_jsonl = []

    for file in tqdm(files):
        # load and split text
        md = html2markdown(os.path.join(dir, file))
        md = io.StringIO(md)
        chunks = load_and_split_text(filedir=file, md=md, chunk_size=chunk_size, chunk_overlap=overlap)

        # get embedding and store in vector store
        random_id = str(random.randint(0, 1000000))
        db = Chroma.from_documents(chunks, ZhipuAIEmbeddings(), persist_directory='vector_store/' + random_id)

        # run tasks
        result = {}
        for t in task_for_llm:
            try:
                # similarity search
                docs = db.similarity_search(t["search_query"], k=t["top_n"])
                #Add
                combined_content = "\n".join([x.page_content for x in docs])

                print(docs)
                # LLM
                res = t["task_chain"].invoke(input={"paper_part": "\n".join([x.page_content for x in docs])})["text"]
                res = t["parser"].parse(res).dict()
                state = "success"

            except Exception as e:
                res = str(e)

                state = "failed"

            # deal with the result
            result[t["task_name"]] = {
                "file": file,
                "date": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "state": state,
                "response": res
            }

        result_jsonl.append(result)

        # write result to jsonl
        with jsonlines.open('result.jsonl', mode='a') as writer:
            writer.write(result)

    print(result_jsonl)



