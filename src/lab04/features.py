"""Признаки из дней наблюдения и целевые метки по будущим сессиям."""

import pandas as pd


def player_features(df: pd.DataFrame, cutoff: int = 20) -> pd.DataFrame:
    """Агрегирует сессии до cutoff включительно в 16 признаков на игрока.

    Индекс результата — player_id. Тренд активности рассчитан для границ
    0–10 и 11–20, принятых в основном эксперименте.
    """
    # Фильтруем события до группировки, чтобы будущие сессии не попали в признаки.
    observed = df.loc[df.day.between(0, cutoff)].copy()
    if observed.empty:
        raise ValueError("No sessions in observation window")
    g = observed.groupby("player_id", sort=True)
    f = pd.DataFrame(
        {
            "n_sessions": g.session_id.nunique(),
            "avg_len": g.length_s.mean(),
            "total_len": g.length_s.sum(),
            "kills_per_session": g.kills.mean(),
            "deaths_per_session": g.deaths.mean(),
            # Сглаживание +1 в числителе и знаменателе защищает от деления на ноль.
            "kd_ratio": (g.kills.sum() + 1) / (g.deaths.sum() + 1),
            "explored_mean": g.explored.mean(),
            "chats_per_session": g.chats.mean(),
            "active_days": g.day.nunique(),
            "last_day": g.day.max(),
        }
    )
    f["sessions_per_active_day"] = f.n_sessions / f.active_days
    # Выборочное стандартное отклонение для одной сессии заменяем на 0.
    f["len_std"] = g.length_s.std().fillna(0)
    # Среднее булева флага даёт долю сессий между 00:00 и 05:59.
    f["night_share"] = observed.assign(night=observed.hour.lt(6)).groupby("player_id").night.mean()
    # Наклон прямой length_s от day равен сумме (d−d̄)(l−l̄) / сумме (d−d̄)², в секундах за день.
    # Если все сессии в один день, знаменатель равен нулю и берём наклон 0.
    centered_day = observed.day - g.day.transform("mean")
    centered_len = observed.length_s - g.length_s.transform("mean")
    num = (centered_day * centered_len).groupby(observed.player_id).sum()
    den = centered_day.pow(2).groupby(observed.player_id).sum()
    f["length_trend"] = num.div(den.replace(0, float("nan"))).fillna(0)
    early = observed[observed.day <= 10].groupby("player_id").size().reindex(f.index, fill_value=0)
    late = observed[observed.day > 10].groupby("player_id").size().reindex(f.index, fill_value=0)
    # Сравниваем сессии в день за первые 11 и за последние 10 дней наблюдения.
    # Деление на среднюю частоту за 21 день даёт относительное изменение.
    f["activity_trend"] = (late / 10 - early / 11) / ((early + late) / 21)
    # Сколько дней к моменту прогноза прошло с последней сессии.
    f["recency"] = cutoff - f.last_day
    return f


def churn_labels(df: pd.DataFrame, index: pd.Index) -> pd.Series:
    """Ставит 1 при отсутствии визитов в дни 21–30 и 0 при любом визите.

    Метки вычисляются из дней событий в порядке индекса признаков.
    Готовый столбец churned из CSV используется для сверки в тестах и ноутбуке.
    """
    returning = set(df.loc[df.day.between(21, 30), "player_id"])
    return pd.Series([int(pid not in returning) for pid in index], index=index, name="churned")
