"""Text that a model writes alone, as rows of tokens [chats, length]. It answers questions, and if there are none it
also writes the questions. The rows serve as samples for `compress` and as the source of the table of likely next
tokens."""
import numpy as np

from .core import run


def frame(model):
    """The fixed tokens of a chat: before the first question, between question and answer, between answer and
    question."""
    one, other = (model.chat([dict(role='user', content=c)]).tolist() for c in 'ab')
    same = next(i for i, (x, y) in enumerate(zip(one, other)) if x != y)
    ask, answer = one[:same], one[same + 1:]
    talk = [dict(role='user', content='a'), dict(role='assistant', content='b'), dict(role='user', content='a')]
    two = model.chat(talk).tolist()
    return ask, answer, two[len(one) + 1:len(two) - len(answer) - 1]


def draw(rng, tokens, scores, temperature, top_p):
    """One token per row from its best tokens."""
    p = np.exp((scores - scores[:, :1]) / temperature[:, None])
    p /= p.sum(1, keepdims=True)
    p[np.cumsum(p, 1) - p >= top_p] = 0
    c = np.cumsum(p, 1)
    return tokens[np.arange(len(p)), (c > rng.random(len(p))[:, None] * c[:, -1:]).argmax(1)]


def last_states(jobs):
    """The state after the last token of every (session, tokens), with as few passes over the weights as possible."""
    out, group, size = [], [], 0
    for session, tokens in jobs:
        if size + len(tokens) > 256 and group:
            out += [h[-1] for h in run(group)]
            group, size = [], 0
        if len(tokens) > 256:
            out.append(session.append(tokens))
        else:
            group.append((session, tokens))
            size += len(tokens)
    return np.stack(out + [h[-1] for h in run(group)] if group else out)


def write(model, count, length, questions=(), temperature=(0.3, 0.8), seed=0, together=64, longest=60, log=None):
    """`count` chats of `length` tokens. Every chat uses one of the temperatures for its answers. A chat whose answer
    ends goes on with the next question. longest: most tokens of a question that the model writes."""
    rng, rows = np.random.default_rng(seed), []
    ask, answer, after = frame(model)
    ends = {answer[0], *(t for t in range(8) if t in (ask + after))}  # the special tokens of the template
    questions = [model.encode(q).tolist() for q in questions]

    def question():
        """A given question and the start of its answer, or nothing."""
        return questions[rng.integers(len(questions))] + answer if questions else []

    while len(rows) < count:
        n = min(together, count - len(rows))
        chat = [ask + question() for _ in range(n)]
        sessions = [model.session(length) for _ in chat]
        writes = np.full(n, not questions)  # is the model writing a question?
        since = np.zeros(n, int)
        warm = rng.choice(temperature, n)
        live, new = list(range(n)), [list(c) for c in chat]
        while live:
            tokens, scores = model.select(last_states([(sessions[i], new[i]) for i in live]), 64, False)
            asks = writes[live]
            token = draw(rng, tokens, scores, np.where(asks, 1., warm[live]), np.where(asks, .99, .95)[:, None])
            for i, t in zip(live, token.tolist()):
                since[i] += 1
                over = t in ends or (writes[i] and since[i] >= longest)
                if not over:
                    new[i] = [t]
                elif writes[i]:
                    new[i], writes[i], since[i] = list(answer), False, 0
                else:
                    new[i], writes[i], since[i] = after + question(), not questions, 0
                chat[i] += new[i]
            live = [i for i in live if len(chat[i]) < length]
        for s in sessions:
            s.close()
        rows += [c[:length] for c in chat]
        if log:
            log(f'{len(rows)} of {count} chats')
    return np.array(rows, 'i4')
