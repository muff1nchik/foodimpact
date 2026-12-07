const paths = {
  store: 'M4 8h16l1 13H3L4 8Zm4 0V6a4 4 0 0 1 8 0v2',
  fund: 'M3 5h12v13H3V5Zm12 4h4l3 4v5h-7m-8 0a2 2 0 1 0 4 0m5 0a2 2 0 1 0 4 0',
  family: 'M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2m20 0v-2a4 4 0 0 0-3-4m-3-12a4 4 0 0 1 0 8M13 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z',
  pin: 'M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 0 1 16 0Zm-5 0a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
  clock: 'M12 6v6l4 2m6-2a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z',
}

export function ScreenIcon({ name }: { name: keyof typeof paths }) {
  return (
    <svg className="screen-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d={paths[name]} />
    </svg>
  )
}
