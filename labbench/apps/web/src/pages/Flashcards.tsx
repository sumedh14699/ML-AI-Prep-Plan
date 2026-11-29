import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useProgress } from "../store";
import { GLOSSARY } from "../data/glossary";
import { getLesson } from "../lessons";

export function Flashcards() {
  const { cards, quizBank, reviewCard } = useProgress();
  const [deck, setDeck] = useState<"quiz" | "glossary">("quiz");
  const [shown, setShown] = useState(false);
  const [tick, setTick] = useState(0);
  const now = Date.now();
  const due = useMemo(() => {
    if (deck === "quiz") return Object.keys(quizBank).filter((k) => (cards[k]?.due ?? 0) <= now);
    return GLOSSARY.map((g) => "g:" + g.term).filter((k) => (cards[k]?.due ?? 0) <= now);
  }, [deck, cards, quizBank, tick]);
  const key = due[0];
  const answer = (knew: boolean) => {
    reviewCard(key, knew);
    setShown(false);
    setTick((t) => t + 1);
  };
  const boxes = [0, 1, 2, 3, 4].map((b) => Object.entries(cards).filter(([k, c]) => (deck === "quiz" ? !k.startsWith("g:") : k.startsWith("g:")) && c.box === b).length);
  let front: React.ReactNode = null,
    back: React.ReactNode = null,
    lessonId: string | undefined;
  if (key && deck === "quiz") {
    const q = quizBank[key];
    front = <p className="cardq">{q.question}</p>;
    back = (
      <>
        <p>
          <b>{q.options[q.answer]}</b>
        </p>
        <p className="muted">{q.explain}</p>
      </>
    );
    lessonId = q.lesson;
  } else if (key) {
    const g = GLOSSARY.find((x) => "g:" + x.term === key)!;
    front = <p className="cardq">What is "{g.term}"?</p>;
    back = <p>{g.def}</p>;
    lessonId = g.lesson;
  }
  return (
    <main className="page">
      <h1>Flashcards</h1>
      <p className="muted">Spaced repetition (Leitner boxes): cards you know come back after 1, 3, 7, then 16 days; cards you miss return today. Quiz cards appear after you answer quizzes in lessons.</p>
      <div className="seg">
        <button className={deck === "quiz" ? "on" : ""} onClick={() => { setDeck("quiz"); setShown(false); }}>
          From your quizzes ({Object.keys(quizBank).length})
        </button>
        <button className={deck === "glossary" ? "on" : ""} onClick={() => { setDeck("glossary"); setShown(false); }}>
          Glossary terms ({GLOSSARY.length})
        </button>
      </div>
      <div className="leitner">
        {boxes.map((n, i) => (
          <span key={i}>
            box {i + 1}: <b>{n}</b>
          </span>
        ))}
        <span>
          due now: <b>{due.length}</b>
        </span>
      </div>
      {key ? (
        <div className="block flashcard">
          {front}
          {shown ? (
            <>
              {back}
              {lessonId && getLesson(lessonId) && (
                <p className="small">
                  Review: <Link to={`/lesson/${lessonId}`}>{getLesson(lessonId)!.meta.title}</Link>
                </p>
              )}
              <div className="row">
                <button onClick={() => answer(false)}>Not yet</button>
                <button className="primary" onClick={() => answer(true)}>
                  I knew it
                </button>
              </div>
            </>
          ) : (
            <button className="primary" onClick={() => setShown(true)}>
              Show answer
            </button>
          )}
        </div>
      ) : (
        <p className="block">{deck === "quiz" && Object.keys(quizBank).length === 0 ? "No quiz cards yet. Answer some quizzes in lessons first." : "Nothing due. Come back later. 🎉"}</p>
      )}
    </main>
  );
}
