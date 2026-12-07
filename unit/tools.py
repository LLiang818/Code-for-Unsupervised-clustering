from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import html2text
def load_and_split_text(filedir, md, chunk_size, chunk_overlap):
    """
    Split the text according to split_length, and overlap_length is the overlap length
    """
    loader = UnstructuredMarkdownLoader(file_path=None, file=md)
    # loader = UnstructuredMarkdownLoader(file_path=filedir)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len)
    chunks = loader.load_and_split(splitter)

    for i in range(len(chunks)):
        chunks[i].metadata = {"source": filedir}

    return chunks

def html2markdown(filedir):
    with open(filedir, 'r', encoding='utf-8') as f:
        html = f.read()
    markdown = html2text.html2text(html)
    # Delete the content after "### References" at the end.
    index = markdown.find('### References')
    if index != -1:
        markdown = markdown[:index]

    return markdown