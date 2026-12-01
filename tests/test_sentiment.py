import json, sys, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core, sentiment

def analyze(text):
    data=core.parse_records(json.dumps([{'id':'demo','text':text}]),'test.json')
    return data,core.analyze(data)

class SentimentTests(unittest.TestCase):
    def test_supported_irony_is_negative(self):
        for text in ['这服务真棒，三天都没人回复。','这服务真棒！三天都没人回复。','真是贴心，买了三天，坏了。','发货真快，一周还没发货。','好一个贴心客服，让我等了三天。','真是谢谢你，让我白等了三天。','三天没人回复，这客服可真厉害。','呵呵，这质量用一天就坏了。','这也叫服务？','这样也算合理？']:
            with self.subTest(text=text):
                data,a=analyze(text);s=core.record_sentiments(data,a)[0]
                self.assertEqual(s['emotion'],'负向')
                self.assertTrue(any(x['sentiment_kind'] in ('反讽','反问') for x in a['items']))
                self.assertTrue(s['needs_review'])
                self.assertTrue(all(x['quote'] in text for x in a['items']))
    def test_no_false_irony_on_sincere_praise(self):
        for text in ['服务真好，回复很及时。','客服很耐心，感谢你。','质量很好，没有故障。','服务真棒，问题解决了。','这个功能支持导出。']:
            with self.subTest(text=text):
                data,a=analyze(text);self.assertFalse(core.record_sentiments(data,a)[0]['sarcasm'])
                self.assertNotIn('负向',[x['emotion'] for x in a['items']])
    def test_local_negation_scope(self):
        cases={'价格不贵。':'正向','首发价格不合理。':'负向','不太满意。':'负向','不是不好用。':'正向','不是不贵。':'负向','质量没有问题。':'正向','没有任何故障。':'正向','一点问题也没有。':'正向','质量不是一般的差。':'负向','不是一般的好。':'正向','我不认可。':'负向','质量不差。':'正向','我没有不满意。':'正向'}
        for text,want in cases.items():
            with self.subTest(text=text):self.assertEqual(sentiment.classify(text)['emotion'],want)
    def test_mixed_is_not_sarcasm(self):
        for text in ['服务很好，但价格贵。','质量差，但客服耐心。','客服真棒，不过价格太贵。','质量差但客服耐心。','价格太贵，客服真好。']:
            with self.subTest(text=text):
                data,a=analyze(text);s=core.record_sentiments(data,a)[0]
                self.assertEqual(s['emotion'],'混合');self.assertFalse(s['sarcasm'])
    def test_ambiguous_slang_not_forced_negative(self):
        for text in ['呵呵。','绝了。','笑死。','真有你的。','客服可真厉害。']:
            with self.subTest(text=text):self.assertEqual(sentiment.classify(text)['emotion'],'不确定')
    def test_neutral_and_information_questions(self):
        for text in ['发布会在周五举行。','价格是多少？','这个支持退款吗？','什么时候发货？','我在贵阳买了这个。','两个版本差不多。']:
            with self.subTest(text=text):self.assertEqual(sentiment.classify(text)['emotion'],'中性')
    def test_sentence_and_reported_scope(self):
        data,a=analyze('听说质量差，但我觉得很好。什么时候发货？客服耐心。')
        self.assertEqual([x['emotion'] for x in a['items']],['不确定','正向','中性','正向'])
        _,a=analyze('这服务真棒。价格太贵。')
        self.assertFalse(any(x['sentiment_kind']=='反讽' for x in a['items']))
    def test_source_span_and_deduplication(self):
        text='  这客服可真厉害，\t三天没人回复。\n价格不贵。'
        data,a=analyze(text)
        self.assertTrue(all(x['quote'] in text for x in a['items']))
        self.assertEqual(len(core.record_sentiments(data,a)),1)
    def test_empty_punctuation_still_has_record_label(self):
        data,a=analyze('！！！');self.assertTrue(a['items']);self.assertEqual(len(core.record_sentiments(data,a)),1)
    def test_irony_confirmation_and_exclusion(self):
        data,a=analyze('这服务真棒，三天没人回复。');x=a['items'][0]
        s=core.record_sentiments(data,a,{x['id']:{'status':'已确认'}})[0]
        self.assertEqual(s['emotion'],'负向');self.assertFalse(s['needs_review'])
        s=core.record_sentiments(data,a,{x['id']:{'status':'排除'}})[0]
        self.assertEqual(s['emotion'],'无有效片段');self.assertFalse(s['sarcasm'])
    def test_legacy_analysis_readable_without_replacing_data(self):
        data,_=analyze('旧项目。');a={'items':[{'id':'old','source_id':'demo','emotion':'不确定','quote':'旧项目。','topic':'其他观点'}]}
        self.assertTrue(core.record_sentiments(data,a)[0]['needs_review'])
    def test_model_irony_schema_and_prompt(self):
        data,_=analyze('这服务真棒，三天没人回复。')
        item={'source_id':'demo','quote':data[0]['text'],'topic':'售后与响应','opinion':'抱怨回复迟缓','emotion':'负向','sentiment_kind':'反讽','sentiment_confidence':'中','reason':'表面赞扬与三天未回复冲突'}
        with patch('core.llm',return_value={'items':[item]}) as mock:
            a=core.analyze(data,'model')
            self.assertIn('实际表达的态度',mock.call_args.args[0])
            self.assertTrue(core.record_sentiments(data,a)[0]['sarcasm'])
        for field,bad in [('sentiment_kind','瞎猜'),('sentiment_confidence','99%'),('reason',[])]:
            with self.subTest(field=field),self.assertRaises(ValueError):core.validate_items([dict(item,**{field:bad})],data)
    def test_model_missing_source_rejected(self):
        data=core.parse_records('[{"id":"a","text":"贵"},{"id":"b","text":"好用"}]','x.json')
        with self.assertRaises(ValueError):core.validate_items([dict(source_id='a',quote='贵',topic='价格',opinion='贵',emotion='负向')],data)

if __name__=='__main__':unittest.main()
