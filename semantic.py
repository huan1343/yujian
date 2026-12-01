"""Optional local dense retrieval. Explicit opt-in; never downloads a model."""
import hashlib, json, os

_cache={}

def search(items,question,topic='',limit=8):
    if topic: items=[x for x in items if x['topic']==topic]
    if not items:return []
    model_path=os.environ.get('YUJIAN_EMBEDDING_MODEL','')
    if not model_path: raise ValueError('语义检索需设置 YUJIAN_EMBEDDING_MODEL 为本地 SentenceTransformer 模型目录。')
    try:
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer
    except ImportError: raise ValueError('语义检索依赖未安装，请安装 requirements-full.txt。') from None
    if _cache.get('model_path')!=model_path:
        _cache.clear()
        _cache['model']=SentenceTransformer(model_path,local_files_only=True,trust_remote_code=False)
        _cache['model_path']=model_path
    model=_cache['model'];digest=hashlib.sha256(json.dumps(items,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if _cache.get('digest')!=digest:
        if 'client' not in _cache:_cache['client']=chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        client=_cache['client']
        if 'collection' in _cache:client.delete_collection('yujian_evidence')
        col=client.create_collection('yujian_evidence',metadata={'hnsw:space':'cosine'},embedding_function=None)
        vectors=model.encode([x['topic']+'：'+x['quote'] for x in items],normalize_embeddings=True).tolist()
        for start in range(0,len(items),500):
            batch=items[start:start+500]
            col.add(ids=[x['id'] for x in batch],documents=[x['quote'] for x in batch],metadatas=[{'source_id':x['source_id'],'topic':x['topic']} for x in batch],embeddings=vectors[start:start+500])
        _cache.update(collection=col,digest=digest)
    result=_cache['collection'].query(query_embeddings=model.encode([question],normalize_embeddings=True).tolist(),n_results=min(limit*2,len(items)),include=['distances'])
    lookup={x['id']:x for x in items};out=[];seen=set()
    threshold=float(os.environ.get('YUJIAN_SEMANTIC_THRESHOLD','0.5'))
    for rid,distance in zip(result['ids'][0],result['distances'][0]):
        item=lookup[rid];key=(item['source_id'],item['quote']);similarity=1-distance
        if similarity>=threshold and key not in seen:out.append(dict(item,similarity=round(similarity,3)));seen.add(key)
        if len(out)>=limit:break
    return out
