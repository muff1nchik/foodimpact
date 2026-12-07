import { StrictMode, useCallback, useEffect, useLayoutEffect, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { About } from './About'
import { api, type DemoAccounts } from './api'
import { DEMO_GUIDE, DemoGuide } from './DemoGuide'
import { Experiment } from './Experiment'
import { Family } from './Family'
import { FreshRetailForecast } from './FreshRetailForecast'
import { Fund } from './Fund'
import { Store } from './Store'
import { ErrorBox, Loading, useResource } from './ui'
import x5 from './assets/x5.svg'
import './styles.css'
import './screens.css'
import './forecast.css'

// Выбранная роль, магазин и семья хранятся в адресе, поэтому переживают обновление страницы.
const VIEWS = [
  { path: 'about', title: 'О проекте' },
  { path: 'store', title: 'Магазин' },
  { path: 'fund', title: 'Фонд' },
  { path: 'family', title: 'Семья' },
]

function selectAccount<T extends { id: string }>(accounts: T[], id: string | undefined, legacyPrefix: string) {
  // Старые ссылки содержали номер, а новые используют идентификатор записи.
  const legacyId = id && /^\d+$/.test(id) ? legacyPrefix + id : undefined
  return accounts.find((account) => account.id === id)
    ?? accounts.find((account) => account.id === legacyId)
    ?? accounts[0]
}

function App() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const onChange = () => setHash(location.hash)
    addEventListener('hashchange', onChange)
    return () => removeEventListener('hashchange', onChange)
  }, [])
  const [path, query] = hash.split('?')
  const [, view, id, extra] = path.split('/')
  const current = VIEWS.some((v) => v.path === view) ? view : 'about'
  const isGuide = current === 'about' && id === 'demo'
  const demoStep = new URLSearchParams(query).get('demo')
  const returnToGuide = current !== 'about' && demoStep && /^[1-5]$/.test(demoStep)
  const demoQuery = returnToGuide ? `?demo=${demoStep}` : ''
  const isForecast = current === 'fund' && id === 'forecast'
  const pageClass = current === 'fund' && id === 'experiment' ? undefined : `${current}-page`
  useLayoutEffect(() => { window.scrollTo(0, 0) }, [current, id])

  return (
    <>
      <header className="top">
        <div className="top-inner">
          <a className="brand" href="#/about"><span className="brand-mark" aria-hidden="true"><i /></span>FoodImpact AI</a>
          <nav className="top-links" aria-label="Роль">
            {VIEWS.map((v) => <a key={v.path} href={`#/${v.path}`} aria-current={current === v.path ? 'page' : undefined}>{v.title}</a>)}
          </nav>
          <div className="contest">
            {returnToGuide
              ? <a className="demo-return" href={`${DEMO_GUIDE}/${demoStep}`} aria-label={`Вернуться к шагу ${demoStep} инструкции`}>К шагу {demoStep}</a>
              : <span>Демо для конкурса</span>}
            <img src={x5} width="54" height="36" alt="X5" />
          </div>
        </div>
      </header>
      <div className="page-surface">
        {!isForecast && <div className="demo">Демо на синтетических данных. Передачи, закупки и роли только моделируются.</div>}
        <main className={pageClass}>
          {current === 'about' && (isGuide ? <DemoGuide step={extra} /> : <About />)}
          {current === 'store' && <Accounts>{(a) => {
            const store = selectAccount(a.stores, id, 'store-')
            if (!store) return <p>Магазинов в демо-данных нет.</p>
            return (<>
              <Picker label="Магазин" value={store.id} options={a.stores.map((s) => [s.id, s.name])} onChange={(v) => (location.hash = `#/store/${v}${demoQuery}`)} />
              <Store key={store.id} token={store.token} name={store.name} />
            </>)
          }}</Accounts>}
          {current === 'fund' && (<>
            <nav className="tabs fund-tabs" aria-label="Раздел фонда">
              <a href="#/fund" aria-current={id !== 'experiment' && !isForecast ? 'page' : undefined}>Текущий план</a>
              <a href="#/fund/experiment" aria-current={id === 'experiment' ? 'page' : undefined}>Сравнение стратегий (симуляция)</a>
              <a href="#/fund/forecast" aria-current={isForecast ? 'page' : undefined}>Прогноз на реальных продажах</a>
            </nav>
            {id === 'experiment' && <Experiment scenario={extra} />}
            {isForecast && <FreshRetailForecast pair={extra} />}
            {id !== 'experiment' && !isForecast && <Fund jumpToRides={id === 'route'} />}
          </>)}
          {current === 'family' && <Accounts>{(a) => {
            const family = selectAccount(a.households, id, 'hh-')
            if (!family) return <p>Семей в демо-данных нет.</p>
            return (<>
              <Picker label="Семья" value={family.id} options={a.households.map((h) => [h.id, h.label])} onChange={(v) => (location.hash = `#/family/${v}${demoQuery}`)} />
              <Family key={family.id} token={family.token} />
            </>)
          }}</Accounts>}
        </main>
      </div>
    </>
  )
}

/** Списки демо-магазинов и семей приходят из данных API, а не из кода интерфейса. */
function Accounts({ children }: { children: (a: DemoAccounts) => ReactNode }) {
  const load = useCallback(() => api<DemoAccounts>('', '/demo/accounts'), [])
  const { data, error } = useResource(load)
  return data ? <>{children(data)}</> : <><ErrorBox error={error} /><Loading failed={!!error} /></>
}

function Picker({ label, value, options, onChange }: { label: string; value: string; options: [string, string][]; onChange: (v: string) => void }) {
  return (
    <label className="picker">{label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map(([v, name]) => <option key={v} value={v}>{name}</option>)}
      </select>
    </label>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
