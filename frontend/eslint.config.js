import js from '@eslint/js'
import globals from 'globals'
import react from 'eslint-plugin-react'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import { defineConfig, globalIgnores } from 'eslint/config'

export default defineConfig([
  globalIgnores(['dist']),
  {
    files: ['**/*.{js,jsx}'],
    extends: [
      js.configs.recommended,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
      parserOptions: {
        ecmaVersion: 'latest',
        ecmaFeatures: { jsx: true },
        sourceType: 'module',
      },
    },
    plugins: { react },
    rules: {
      'no-unused-vars': ['error', { varsIgnorePattern: '^[A-Z_]' }],
      // Компонент, использованный в JSX без импорта, роняет весь экран в
      // белое, а не выдаёт ошибку в консоль. Ни сборка Vite, ни базовый
      // no-undef такого не видят: varsIgnorePattern выводит имена с большой
      // буквы из-под проверки, а JSX-элементы базовый линтер не отслеживает.
      // Так в main уехал NIfTIViewer без импорта Tooltip — кнопка «Показать
      // доли» давала белый экран.
      'react/jsx-no-undef': 'error',
    },
  },
])
