# Отдельное демо FoodImpact для жюри

Стенд запускается как проект Docker Compose `foodimpact-jury` со своим томом `foodimpact-jury_pgdata`. Ссылка для посетителя — `https://<домен>/#/about/demo`. Caddy принимает HTTPS. Для сценария доступны три синтетические роли без входа по паролю.

Инструкция открывается сразу. При первом запросе данных API выдаёт серверную cookie и заполняет отдельную PostgreSQL-схему исходными синтетическими данными. Магазин, фонд и семья используют эту схему. Перезагрузка сохраняет прогресс. Независимый профиль браузера или отдельный приватный сеанс получают чистое состояние.

У cookie установлены `HttpOnly`, `Secure`, `SameSite=Lax` и путь `/api`. По умолчанию сессия действует 24 часа с создания. При выдаче новых сессий API удаляет истёкшие схемы. Лимит — 40 схем, при заполнении новые посетители получают сообщение с предложением попробовать позже. Срок и лимит задаются в окружении. Если сессия истекла во время работы, перезагрузка начинает новый сценарий.

## Подготовка VPS

- Linux VPS, доступ по SSH с ключом и Docker с плагином Compose. Для сборки трёх сервисов на самом VPS удобно взять 2 vCPU, 4 ГБ RAM и около 40 ГБ диска.
- Публичный IPv4 и домен или поддомен. Создайте запись DNS типа `A` на IPv4 сервера. Если есть запись `AAAA`, она должна указывать на рабочий IPv6 этого VPS.
- Во входящих правилах VPS откройте `80/tcp` и `443/tcp` для сайта и выдачи сертификата, SSH оставьте для администратора. Порты PostgreSQL, FastAPI и внутреннего Nginx удаляются из итоговой конфигурации Compose.
- Используйте Docker Compose с поддержкой тега `!reset`. Версию можно проверить командой `docker compose version`.

## Перенос кода на сервер

Если проект ещё не опубликован в Git, из корня локальной папки после завершения работы над сценарием можно упаковать только файлы для сборки. В архив входят код и готовые демо-артефакты.

```sh
tar -czf /tmp/foodimpact-jury.tgz \
  compose.yaml \
  backend/.dockerignore backend/Dockerfile backend/pyproject.toml backend/uv.lock \
  backend/alembic.ini backend/app backend/migrations \
  backend/experiments/results/block2-pass1/summary.json \
  backend/experiments/results/block2-pass1/config.json \
  frontend/.dockerignore frontend/Dockerfile frontend/package.json frontend/package-lock.json \
  frontend/index.html frontend/tsconfig.json frontend/tsconfig.app.json \
  frontend/vite.config.ts frontend/nginx.conf frontend/src \
  deploy/jury/.env.example deploy/jury/compose.yaml deploy/jury/Caddyfile deploy/jury/README.md
```

Передайте архив на VPS по SSH, распакуйте в отдельный каталог, например `~/foodimpact-jury`, и перейдите в него. Файл с настройками создаётся уже на VPS.

## Запуск из корня проекта на VPS

Для новой установки создайте конфигурацию. У действующего стенда используйте его существующий файл и пароль PostgreSQL.

```sh
cp -n deploy/jury/.env.example deploy/jury/.env
chmod 600 deploy/jury/.env
openssl rand -hex 24
```

Укажите домен без схемы и пути в `JURY_DOMAIN`. Для новой базы вставьте случайную строку из OpenSSL в `JURY_DB_PASSWORD`. При необходимости задайте `GUEST_SESSION_LIMIT` и `GUEST_SESSION_TTL_SECONDS`. Файл `.env` исключён из Git.

Для перехода действующего стенда сохраните предыдущий комплект файлов и снимок его базы. Выполняйте обновление после ревью. Команда `up` сохраняет существующий том и применяет миграцию реестра; первые гостевые схемы создаются из seed. Для отката остановите проект и восстановите комплект файлов, настройки Caddy и снимок базы до миграции.

Команды ниже используют полное имя отдельного проекта и оба Compose-файла.

```sh
jury() {
  docker compose -p foodimpact-jury --env-file deploy/jury/.env \
    -f compose.yaml -f deploy/jury/compose.yaml "$@"
}

jury config --quiet
jury up -d --build --wait
jury ps
```

## Проверка перед отправкой ссылки

1. На изолированной копии выполните `sh scripts/e2e.sh --guest`. Прогон использует отдельный проект `foodimpact-e2e` с временным томом.
2. После обновления VPS откройте `https://<домен>/#/about/demo` с телефона через внешнюю сеть. Проверьте доверенный HTTPS и вход без пароля. На первом переходе в кабинет проверьте флаги cookie.
3. Пройдите сценарий в одном браузере. Убедитесь, что другой браузер видит исходный бюджет, пустой план и неподтверждённые партии. Перезагрузите первый браузер и проверьте его утверждённый набор.
4. Передайте жюри ссылку `https://<домен>/#/about/demo`.

Для временной остановки используйте `jury stop`, для диагностики — `jury logs --tail 80 caddy api`. Пароль PostgreSQL задаётся при первом запуске базы и хранится вместе с конфигурацией VPS.

Справочники — [объединение Compose-файлов](https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/), [автоматический HTTPS](https://caddyserver.com/docs/automatic-https).
