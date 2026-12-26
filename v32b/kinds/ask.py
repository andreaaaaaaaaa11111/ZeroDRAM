"""Lets Qwen4 write sample texts of several kinds: kinds/KIND.N.txt with question and answer. The last two of a kind are for tests."""
import json, os, sys, time, urllib.request
PORT = int(sys.argv[1])
K = {
 'it': ["Spiegami la fotosintesi come se avessi dodici anni.", "Scrivi una mail cortese al padrone di casa: la caldaia è rotta da tre giorni.", "Quali sono le cause principali della prima guerra mondiale?",
        "Dammi la ricetta della parmigiana di melanzane con le dosi per quattro persone.", "Devo scegliere tra affitto e mutuo: quali sono i pro e i contro?", "Racconta una breve storia su un faro abbandonato.",
        "Come funziona la partita IVA in regime forfettario?", "Consigliami un itinerario di tre giorni in Sicilia senza auto.", "Riassumi la trama dei Promessi Sposi.", "Come posso dormire meglio la notte?"],
 'en': ["Explain how vaccines work to a curious teenager.", "Write a short cover letter for a junior data analyst position.", "What were the main causes of the fall of the Roman Empire?",
        "Give me a weekly workout plan for beginners without equipment.", "What is the difference between a virus and a bacterium?", "Tell a short story about a clockmaker who can stop time.",
        "How does inflation affect people with savings and people with debts?", "Give me tips for a first trip to Japan in spring.", "Summarize the plot of Hamlet.", "How do I politely decline a meeting invitation?"],
 'eu': ["¿Cuáles son las diferencias entre el clima mediterráneo y el atlántico?", "Escribe una carta formal para reclamar un vuelo cancelado.", "Explique-moi le fonctionnement du Parlement européen.", "Donne-moi une recette de ratatouille pour quatre personnes.",
        "Erkläre mir den Unterschied zwischen Aktien und Anleihen.", "Schreibe eine kurze Geschichte über einen alten Zug.", "Explica em português como funciona a energia solar em casa.", "Leg in het Nederlands uit waarom de lucht blauw is.",
        "Resume la vida de Miguel de Cervantes.", "Quels sont les avantages du télétravail ?"],
 'ru': ["Объясни, почему меняются времена года.", "Напиши вежливое письмо коллеге с просьбой перенести встречу.", "Расскажи кратко о причинах революции 1917 года.", "Как приготовить борщ на шесть порций?",
        "Поясни українською, як працює фотосинтез.", "Напиши коротке оповідання про старий млин.", "Wyjaśnij po polsku, jak działa giełda.", "Придумай план поездки на три дня в Казань.",
        "Перескажи сюжет «Мастера и Маргариты».", "Як краще вчити іноземну мову?"],
 'zh': ["用简单的话解释一下黑洞是什么。", "帮我写一封请假邮件，因为我要去看医生。", "介绍一下唐朝的主要成就。", "宫保鸡丁怎么做？请给出步骤。",
        "日本語で、富士山について紹介してください。", "日本語で、会議を延期するお願いのメールを書いてください。", "한국어로 김치 만드는 방법을 설명해 주세요.", "한국어로 조선 시대에 대해 간단히 설명해 주세요.",
        "给我一个三天的北京旅行计划。", "日本語で、よく眠るためのコツを教えてください。"],
 'ar': ["اشرح لي كيف تعمل الطاقة الشمسية بكلمات بسيطة.", "اكتب رسالة رسمية لطلب إجازة من العمل.", "हिंदी में समझाइए कि बारिश कैसे होती है।", "हिंदी में एक छोटी कहानी लिखिए एक पुराने पेड़ के बारे में।",
        "Türkçe olarak Osmanlı İmparatorluğu'nun kuruluşunu özetle.", "Türkçe olarak mercimek çorbası tarifi ver.", "Giải thích bằng tiếng Việt vì sao biển có thủy triều.", "Jelaskan dalam bahasa Indonesia cara kerja mesin mobil.",
        "ما هي أهم إنجازات العلماء في العصر الذهبي الإسلامي؟", "Türkçe olarak daha iyi uyumak için öneriler ver."],
 'code': ["Write a Python function that merges overlapping intervals, with tests.", "Write a small REST API in JavaScript with Express for a to-do list.", "Explain this SQL and make it faster: SELECT * FROM orders o WHERE o.customer_id IN (SELECT id FROM customers WHERE city='Rome') ORDER BY o.date DESC;",
          "Write a C++ class for a thread-safe queue with a condition variable.", "Write a React component with a searchable, sortable table in TypeScript.", "Scrivi uno script bash che fa il backup di una cartella e tiene solo gli ultimi sette file.",
          "Write a Rust program that counts words in a file and prints the ten most common ones.", "Find the bug: def mean(xs): total = 0; for x in xs: total += x; return total / len(xs) if xs else None. Then write a version with docstring and type hints in Python.",
          "Write a Python script that reads a CSV file and plots the monthly average with matplotlib.", "Write HTML and CSS for a responsive landing page with a hero and three cards."],
 'math': ["Solve step by step: x^2 - 5x + 6 = 0, then sketch the graph in words.", "Prove that the square root of 2 is irrational.", "A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed? Show the steps.",
          "Compute the integral of x*exp(-x) from 0 to infinity and explain each step.", "Explain Newton's second law with a worked example.", "Calcola la derivata di ln(x^2+1) e spiega i passaggi.",
          "What is the probability of at least one six in four rolls of a die? Explain.", "Balance the reaction: C3H8 + O2 -> CO2 + H2O and explain the method.",
          "Find the eigenvalues of the matrix [[2,1],[1,2]] and explain the method.", "Explain Bayes' theorem with a medical test example, with numbers."]}
for kind, qs in K.items():
    for i, q in enumerate(qs):
        name = f'{kind}.{i}.txt'
        if os.path.exists(name): continue
        t = time.time()
        body = json.dumps(dict(model='x', messages=[dict(role='user', content=q)], max_tokens=340, temperature=.6, seed=i + 1)).encode()
        r = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', body, {'Content-Type': 'application/json'})
        a = json.load(urllib.request.urlopen(r, timeout=300))
        m = a['choices'][0]['message']['content']
        open(name, 'w').write(q + '\n\n' + m)
        print(name, len(m), 'characters', round(time.time() - t, 1), 's', flush=True)
