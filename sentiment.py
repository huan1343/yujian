"""Explainable Chinese sentiment heuristics. No external requests or model weights."""
import re

VERSION = 'sentiment-2.0'
POSITIVE = ('性价比高','解决了','服务周到','态度好','质量好','速度快','很快','挺快','真快','超快','好评','靠谱','优秀','方便','实用','值得','推荐','认可','满意','耐心','及时','划算','喜欢','好用','不错','合理','支持','很好','真好','太好','真棒','太棒','清楚','感谢','厉害','完美','贴心','专业','良心','惊喜','赞同','感动','暖心','欣慰','开心','赞')
NEGATIVE = ('安全隐患','性价比低','无人回应','没人回复','没人理','不回复','没回复','不回应','未回复','没解决','不值','不行','不作为','没发货','不发货','没收到','买不起','翻车','欺骗','骗人','垃圾','糟糕','无语','离谱','恶心','崩溃','黑心','投诉','缩水','拒绝','敷衍','延迟','不透明','太短','虚高','失望','愤怒','不满','故障','漏水','发热','卡顿','崩了','闪退','宕机','甩锅','拖延','推诿','心寒','荒唐','可笑','无耻','恶劣','反对','愚蠢','痛心','悲哀','气愤','愤慨','失职','慢','贵','差','坏','烂','坑')
NEGATORS = ('不是不','并非不','没有不','不能不','不得不','不算','算不上','并不是','并非','不是','不怎么','不太','不够','不很','不再','不','没有','没','未','无')
INTENSIFIER = r'(?:太|很|够|怎么|特别|十分|非常|那么|这么|一点也|一点都|太过|再|多么)?'
REPORTED = re.compile(r'听说|据说|传闻|有人说|有用户反映|尚待核实|未经证实')
UNCERTAIN = re.compile(r'不确定|说不准|难说|或许|也许|可能|是否|是不是|好不好|值不值|贵不贵|怎么选')
SARCASM_CUE = re.compile(r'可真|还真|真是|真够|真棒|真好|真快|太棒|太好|太贴心|太专业|太厉害|真贴心|真专业|所谓的|好一个|真有你的|真行|你可真行|可太|呵呵|🙃|[“「『"](?:优质|贴心|专业|良心|高效|好|棒|快)')
AMBIGUOUS = re.compile(r'呵呵|可真|真是厉害|真有你的|真行|绝了|笑死|🙃|\[狗头\]')
HARM = re.compile(r'(?:等了?|过了?|用了?|买了?|才用|用了不到|刚用).{0,10}(?:天|周|月|小时|分钟).{0,8}(?:还没|没|才|坏|故障|无人|没人)|(?:三|四|五|六|七|八|九|十|[2-9]\d*)天.{0,6}(?:没|不|无人)|(?:让我|把我).{0,8}(?:气|等|坑|骗|折腾)|(?:一年|几年|下辈子).{0,6}(?:到|发货|回复)|用(?:脚|屁股).{0,5}(?:做|写|设计)')
RHETORICAL = re.compile(r'(?:这|这样|这种|这也|这就|就这).{0,10}(?:也叫|也配|算什么|叫|算|配|还敢|还好意思)|(?:难道|怎么|凭什么).{0,12}(?:满意|合理|靠谱|叫好|接受|值得)|谁.{0,5}(?:敢买|敢用|受得了)|好意思.{0,8}(?:卖|收费|收钱)|(?:还有|有没有).{0,4}(?:良心|底线)')
FACTUAL = re.compile(r'多少钱|价格是多少|什么时候|几点|多少天|有货吗|支持.{0,8}(?:吗|么)|怎么(?:联系|退款|退货|使用|操作)|求推荐')
CONTRAST = re.compile(r'^\s*(?:但|但是|不过|然而|只是|可惜|可是|而且|另一方面)')

def lexical(text):
    """Longest non-overlapping phrases, then a bounded local negation scope."""
    positive, negative, explanations = [], [], []
    occupied = set()
    special = [
        (r'(?:没(?:有)?|不存在|无)(?:任何|什么|明显)?(?:问题|故障|毛病|安全隐患)', '正向'),
        (r'(?:不是|并非)(?:一般|普通)的?(?:好|棒|差|贵)', None),
        (r'(?:一点|一丝)(?:问题|故障)(?:也|都)(?:没(?:有)?)', '正向'),
    ]
    for pattern, polarity in special:
        for m in re.finditer(pattern, text):
            label = polarity or ('负向' if m.group()[-1] in '差贵' else '正向')
            (positive if label == '正向' else negative).append(m.group())
            explanations.append(m.group()); occupied.update(range(m.start(), m.end()))
    terms = sorted([(w, '正向') for w in POSITIVE] + [(w, '负向') for w in NEGATIVE], key=lambda x: -len(x[0]))
    for word, label in terms:
        for m in re.finditer(re.escape(word), text):
            if any(i in occupied for i in range(m.start(), m.end())): continue
            # Avoid surname/name and unrelated compound matches for single characters.
            if word == '贵' and text[m.start():m.end()+2].startswith(('贵阳','贵族','贵姓')): continue
            if word == '差' and text[m.start():m.end()+2].startswith(('差不多','差异','差距','差别')): continue
            if word == '赞' and text[m.start():m.end()+1] in ('赞助','赞数'): continue
            prefix = text[max(0,m.start()-9):m.start()]
            negator = re.search('(' + '|'.join(map(re.escape, NEGATORS)) + ')' + INTENSIFIER + r'$', prefix)
            actual = label; cue = word
            if negator:
                n = negator.group(1)
                if n not in ('不是不','并非不','没有不','不能不','不得不'):
                    actual = '负向' if label == '正向' else '正向'
                cue = negator.group() + word
                explanations.append('否定范围：' + cue)
            (positive if actual == '正向' else negative).append(cue)
            occupied.update(range(m.start(),m.end()))
    return positive, negative, explanations

def result(emotion, kind, reason, cues=(), review=False, level='中'):
    return dict(emotion=emotion, sentiment_kind=kind, basis=reason,
                sentiment_cues=list(dict.fromkeys(cues))[:8], needs_review=review,
                sentiment_confidence=level)

def classify(text):
    pos, neg, explanations = lexical(text)
    if REPORTED.search(text):
        return result('不确定','转述','转述或待核实表述，不能直接当作作者自己的态度。',[REPORTED.search(text).group()],True,'低')
    if RHETORICAL.search(text) and (pos or neg or re.search(r'这也叫|这也配|好意思|良心|底线',text)):
        return result('负向','反问','反问句式表达质疑或否定，而非普通信息询问。',[RHETORICAL.search(text).group()],True)
    # A polite positive phrase alone is insufficient; require a negative situation too.
    ironic = SARCASM_CUE.search(text)
    harm = HARM.search(text)
    if ironic and (neg or harm) and not re.search(r'不是反讽|没有反讽',text):
        conflict=(neg+([harm.group()] if harm else []))[0]
        return result('负向','反讽',f'“{ironic.group()}”与“{conflict}”的负面情境冲突，按实际抱怨判为负向；建议核对反讽语境。',[ironic.group()]+neg+([harm.group()] if harm else []),True)
    if re.search(r'(?:真是)?(?:谢谢|感谢)你',text) and harm:
        return result('负向','反讽','感谢句式与受损、被拖延的遭遇冲突，按抱怨判为负向；建议复核。',[harm.group()],True)
    if UNCERTAIN.search(text) or (re.search(r'[?？]|(?:吗|么)[。！!\s]*$',text) and not neg):
        return result('中性' if FACTUAL.search(text) else '不确定','询问','信息询问，未表达明确评价。' if FACTUAL.search(text) else '疑问或不确定语气，现有文字不足以确认态度。',review=not bool(FACTUAL.search(text)),level='低')
    if pos and neg:
        return result('不确定','混合待分解','同一片段含正负线索，尚不能可靠区分各自对象。',pos+neg,True,'低')
    if neg:
        return result('负向','否定' if explanations else '直接表达','；'.join(explanations) if explanations else '明确负面评价：'+'、'.join(neg[:4]),neg,level='高')
    if AMBIGUOUS.search(text):
        return result('不确定','语境不足','存在夸张或反讽语气线索，但缺少明确的评价对象或负面情境。',[AMBIGUOUS.search(text).group()],True,'低')
    if pos:
        return result('正向','否定' if explanations else '直接表达','；'.join(explanations) if explanations else '明确肯定评价：'+'、'.join(pos[:4]),pos,level='高')
    if harm:
        return result('负向','负面遭遇','描述等待、受损或异常遭遇。',[harm.group()],level='中')
    return result('中性','未见明显情绪','未匹配到明确情感线索；中性只表示当前规则未识别到倾向。',level='低')

def clauses(text, topic_words):
    """Keep exact source spans; combine adjacent clauses only for supported irony."""
    spans = [(m.start(), m.end()) for m in re.finditer(r'[^。！？!?；;，,\n]+[。！？!?；;，,]?',text) if m.group().strip()]
    split=[]
    for a,b in spans:
        cuts=[a]+[a+m.start() for m in re.finditer(r'但(?:是)?|不过|然而|可是',text[a:b]) if m.start()>0]+[b]
        split.extend(zip(cuts,cuts[1:]))
    spans=split
    spans = spans or [(0,len(text))]
    out=[]; i=0
    while i < len(spans):
        a,b=spans[i]; part=text[a:b].strip()
        merged=False
        for j in range(i+1,min(i+3,len(spans))):
            c,d=spans[j]; other=text[c:d].strip()
            def topics(s): return {k for k,v in topic_words.items() if any(w in s for w in v)}
            pieces=[text[u:v].strip() for u,v in spans[i:j+1]]
            targets=[topics(s) for s in pieces if topics(s)]
            compatible=not targets or bool(set.intersection(*targets))
            # A short, same-topic context window can include exclamations/periods.
            # Explicit contrasts, new paragraphs and distinct topics stay separate.
            if not compatible or any(CONTRAST.search(s) for s in pieces[1:]) or '\n' in text[a:d] or d-a>240: break
            combined=text[a:d].strip()
            if classify(combined)['sentiment_kind']=='反讽':
                out.append(combined);i=j+1;merged=True;break
        if merged:continue
        out.append(part);i+=1
    return out
