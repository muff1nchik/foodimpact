export const REASONS: Record<string, string> = {
  not_confirmed: 'магазин не подтвердил партию',
  expired_by_handover: 'срок истекает к моменту передачи',
  allergens_unknown: 'состав по аллергенам неизвестен',
  allergen_conflict: 'аллерген, противопоказанный семье',
  no_fridge: 'нужен холодильник',
  no_freezer: 'нужна морозилка',
  storage_unknown: 'условия хранения неизвестны',
  budget_insufficient: 'не хватает бюджета на закупку',
  no_safe_product: 'нет подходящего безопасного товара',
  not_planned_yet: 'план ещё не утверждён',
  insufficient_stock: 'остаток партии уменьшился',
  need_exceeded: 'потребность уже закрыта другим планом',
  budget_exceeded: 'остатка бюджета не хватает',
  price_changed: 'цена товара изменилась',
  offer_unavailable: 'товар пропал из каталога',
  category_mismatch: 'категория товара изменилась',
  total_mismatch: 'сумма плана не сходится',
  invalid_quantity: 'количество упаковок некорректно',
  batch_unavailable: 'партия недоступна',
  sku_mismatch: 'товар не совпадает с партией',
  unknown_source: 'неизвестный источник позиции',
  handover_in_past: 'время передачи уже прошло',
  plan_empty: 'в плане не было позиций',
  replaced_by_recalculation: 'черновик заменён пересчётом — утверждайте новый план',
}
export const ERRORS: Record<string, string> = {
  network: 'Нет связи с сервером. Проверьте, что демо запущено.',
  server: 'Сервер не смог выполнить запрос.',
  guest_session_required: 'Гостевая сессия закончилась. Обновите страницу, чтобы начать заново.',
  guest_sessions_full: 'Сейчас все гостевые сессии заняты. Попробуйте открыть демо позже.',
  invalid_input: 'Проверьте введённые значения.',
  already_confirmed: 'Партия уже подтверждена. Обновили данные.',
  batch_expired: 'Срок партии истёк, подтвердить её нельзя.',
  exceeds_on_hand: 'Нельзя подтвердить больше, чем есть на складе.',
  condition_not_checked: 'Отметьте, что пригодность партии проверена.',
  below_spent: 'Бюджет не может быть меньше уже потраченного.',
  plan_stale: 'План устарел и не утверждён. Ничего не списано.',
  plan_empty: 'В плане нет позиций для утверждения.',
  approve_unknown: 'Связь прервалась: неизвестно, утверждён ли план. Обновите страницу, когда связь восстановится. Повторное утверждение не спишет бюджет и остатки дважды.',
  experiment_unavailable: 'Сохранённых результатов эксперимента нет или они повреждены.',
}
export const CATEGORIES: Record<string, string> = { dairy: 'Молочные и аналоги', grain: 'Крупы', bread: 'Хлеб', protein: 'Белковые продукты' }
export const ALLERGENS: Record<string, string> = { milk: 'молоко', gluten: 'глютен' }
export const STORAGE: Record<string, string> = { ambient: 'комнатная температура', chilled: 'холодильник', frozen: 'морозилка' }

export const reason = (code: string) => REASONS[code] ?? code
export const category = (code: string) => CATEGORIES[code] ?? code
/** Разница со знаком: «+4», «−4», «0». */
export const delta = (n: number) => (n > 0 ? `+${n}` : n < 0 ? `−${-n}` : '0')
export const moneyDelta = (kopecks: number) => (kopecks > 0 ? '+' : kopecks < 0 ? '−' : '') + money(Math.abs(kopecks))
export const money = (kopecks: number) =>
  `${Math.floor(kopecks / 100).toLocaleString('ru-RU')},${String(kopecks % 100).padStart(2, '0')} ₽`

/** Рубли из поля ввода в целые копейки без вычислений с плавающей точкой. */
export function parseRubles(value: string): number | null {
  const m = value.replace(/\s/g, '').match(/^(\d{1,9})(?:[.,](\d{1,2}))?$/)
  return m ? Number(m[1]) * 100 + Number((m[2] ?? '').padEnd(2, '0')) : null
}

/** Все даты показываются по Москве, часы и пояс браузера не используются. */
export const when = (iso: string) =>
  new Date(iso).toLocaleString('ru-RU', { timeZone: 'Europe/Moscow', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' }) + ' МСК'
