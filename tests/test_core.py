import json, sys, tempfile, threading, unittest, urllib.request, urllib.error
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core, workflow, server

def rows(texts,authors=None):
    return core.parse_records(json.dumps([{'id':str(i),'text':t,'author':authors[i] if authors else str(i)} for i,t in enumerate(texts)]),'data.json')

class CoreTests(unittest.TestCase):
    def test_bom_csv_and_quoted_newline(self):
        r=core.parse_records('\ufeffid,text\n1,"价格贵，\n客服慢"\n','x.csv');self.assertEqual(len(r),1);self.assertIn('\n',r[0]['text'])
    def test_duplicate_id(self):
        with self.assertRaises(ValueError):core.parse_records('[{"id":"a","text":"x"},{"id":"a","text":"y"}]','x.json')
    def test_missing_text_and_bad_date(self):
        for s in ['[{}]','[{"text":"x","time":"bad"}]','{}','[]']:
            with self.assertRaises(ValueError):core.parse_records(s,'x.json')
    def test_mixed_emotions(self):
        items=core.analyze(rows(['客服响应慢，但态度耐心。']))['items']
        self.assertEqual({x['emotion'] for x in items},{'负向','正向'})
        self.assertEqual({x['topic'] for x in items},{'售后与响应'})
    def test_ambiguous_irony(self):
        items=core.analyze(rows(['客服可真厉害。','听说电池坏了？']))['items']
        self.assertTrue(all(x['emotion']=='不确定' for x in items))
    def test_negation_and_reported_claims_have_separate_scope(self):
        items=core.analyze(rows(['首发价格不合理。','有用户反映设备发热，尚待核实。']))['items']
        self.assertEqual(items[0]['emotion'],'负向')
        self.assertTrue(all(x['emotion']=='不确定' for x in items[1:]))
    def test_quotes_are_original(self):
        data=rows(['产品质量差，但客服态度好。']);items=core.analyze(data)['items']
        self.assertTrue(all(x['quote'] in data[0]['text'] for x in items))
    def test_duplicate_sources_not_independent(self):
        r=rows(['价格太贵。']*4,['a','b','c','d']);g=core.grouped(r,core.analyze(r))[0]
        self.assertEqual(g['independent'],1);self.assertEqual(g['tier'],'待观察')
    def test_unknown_authors_not_independent(self):
        r=rows(['价格贵。','定价虚高。','价格不值。'],['','','']);self.assertEqual(core.grouped(r,core.analyze(r))[0]['independent'],0)
    def test_three_sources_and_exclusion(self):
        r=rows(['价格贵。','定价虚高。','价格不值。']);a=core.analyze(r)
        self.assertEqual(core.grouped(r,a)[0]['tier'],'高置信负面')
        reviews={a['items'][0]['id']:{'status':'排除'}}
        self.assertEqual(core.grouped(r,a,reviews)[0]['tier'],'待观察')
        answer=workflow.ask(r,a,'价格贵',reviews=reviews)
        self.assertNotIn(a['items'][0]['id'],[x['id'] for x in answer['evidence']])
    def test_confidence_updates_after_exclusion(self):
        r=rows(['价格贵。','定价虚高。','价格不值。']);a=core.analyze(r)
        self.assertTrue(all(x['confidence']=='高' for x in a['items']))
        core.annotate_confidence(r,a,{a['items'][0]['id']:{'status':'排除'}})
        self.assertEqual(a['items'][0]['confidence'],'低');self.assertEqual(a['items'][1]['confidence'],'中')
    def test_no_evidence(self):
        r=rows(['价格贵。']);a=workflow.analyze(r);ans=workflow.ask(r,a,'月球陨石')
        self.assertEqual(ans['claims'],[]);self.assertIn('证据不足',ans['limitation'])
    def test_hallucinated_quote_blocked(self):
        with self.assertRaises(ValueError):core.validate_items([{'source_id':'0','quote':'假引文','topic':'价格','opinion':'贵','emotion':'负向'}],rows(['价格贵']))
    def test_hallucinated_citation_blocked(self):
        with self.assertRaises(ValueError):core.validate_claims([{'text':'x','citations':['fake']}],[{'id':'real'}])
    def test_model_pipeline_with_mock(self):
        r=rows(['价格贵。']);extraction={'items':[{'source_id':'0','quote':'价格贵。','topic':'价格','opinion':'定价过高','emotion':'负向'}]}
        with patch('core.llm',return_value=extraction):a=workflow.analyze(r,'model')
        with patch('core.llm',return_value={'claims':[{'text':'样本存在价格负向反馈。','citations':[a['items'][0]['id']]}],'limitation':'样本有限'}):
            ans=workflow.ask(r,a,'价格贵');self.assertEqual(len(ans['claims']),1)
    def test_sample(self):
        r=core.parse_records((Path(__file__).resolve().parents[1]/'sample.json').read_text(encoding='utf-8'),'x.json');a=workflow.analyze(r)
        self.assertEqual(len(r),30);self.assertGreater(len(a['items']),30)
        ans=workflow.ask(r,a,'哪些售后反馈需要复核？');self.assertTrue(ans['evidence'])
        for c in ans['claims']:self.assertTrue(set(c['citations'])<={x['id'] for x in ans['evidence']})

class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.old=server.DB;server.DB=Path(cls.tmp.name)/'test.db'
        cls.http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler);cls.base=f'http://127.0.0.1:{cls.http.server_port}'
        cls.thread=threading.Thread(target=cls.http.serve_forever,daemon=True);cls.thread.start()
    @classmethod
    def tearDownClass(cls):cls.http.shutdown();cls.http.server_close();server.DB=cls.old;cls.tmp.cleanup()
    def request(self,path,body=None,origin=None):
        headers={'Content-Type':'application/json'}
        if origin:headers['Origin']=origin
        req=urllib.request.Request(self.base+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req) as response:return response.read()
    def test_full_flow(self):
        self.assertIn('舆鉴',self.request('/').decode())
        s=json.loads(self.request('/api/sample',{}));self.assertEqual(len(s['records']),30)
        a=json.loads(self.request('/api/ask',{'question':'价格争议有哪些证据？'}));self.assertTrue(a['evidence'])
        rid=a['evidence'][0]['id'];self.request('/api/review',{'id':rid,'status':'排除','note':'测试排除'})
        s=json.loads(self.request('/api/state'));self.assertEqual(s['reviews'][rid]['status'],'排除')
        previous=s['title']
        with self.assertRaises(urllib.error.HTTPError):self.request('/api/import',{'filename':'x.json','content':'bad'})
        self.assertEqual(json.loads(self.request('/api/state'))['title'],previous)
        self.request('/api/clear',{});self.assertEqual(json.loads(self.request('/api/state'))['records'],[])
    def test_cross_origin_write_blocked(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:self.request('/api/clear',{},'https://example.com')
        self.assertEqual(ctx.exception.code,403)
    def test_path_traversal_blocked(self):
        with self.assertRaises(urllib.error.HTTPError):self.request('/../server.py')

    def test_sentiment_import_review_reanalyze_persistence(self):
        data=[{'id':'irony','text':'这服务真棒，三天都没人回复。'}, {'id':'mix','text':'质量差，但客服很耐心。'}]
        s=json.loads(self.request('/api/import',{'filename':'comments.json','content':json.dumps(data)}))
        self.assertEqual([x['emotion'] for x in s['sentiments']],['负向','混合'])
        self.assertTrue(s['sentiments'][0]['sarcasm'])
        rid=s['sentiments'][0]['item_ids'][0]
        s=json.loads(self.request('/api/review',{'id':rid,'status':'已确认','note':'已核对原文语境'}))
        self.assertFalse(s['sentiments'][0]['needs_review'])
        s=json.loads(self.request('/api/review',{'id':rid,'status':'排除','note':'缺少帖文背景'}))
        self.assertEqual(s['sentiments'][0]['emotion'],'无有效片段')
        s=json.loads(self.request('/api/state'));self.assertFalse(s['sentiments'][0]['sarcasm'])
        s=json.loads(self.request('/api/analyze',{'mode':'offline'}))
        self.assertEqual(s['sentiments'][0]['emotion'],'负向')
        self.assertEqual(s['analysis']['sentiment_version'],core.sentiment.VERSION)

if __name__=='__main__':unittest.main(verbosity=2)
